// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

// Copyright (c) 2013, Cisco Systems
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright notice, this
//   list of conditions and the following disclaimer in the documentation and/or
//   other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
// ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
// ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#![deny(unsafe_code)]
// The C++ counterpart is `codec/common/inc/WelsThreadPool.h` /
// `codec/common/src/WelsThreadPool.cpp`: threads created once, fed tasks from a
// queue, signalling when a frame's task count reaches zero.

//! # The persistent worker pool
//!
//! [`WorkerPool`] keeps `N` threads (`openh264-enc-{k}`) alive for the
//! encoder's lifetime and exposes [`WorkerPool::for_each_mut`] (backed by a
//! scoped fork-join `scope` / `spawn_detached` helper) to the encoder's three
//! slice forks (`EncodeFixedSlicesForked`, `EncodeSizeLimitedSlicesForked`,
//! `UpdateMbMapForked` in `slice_multi_threading.rs`), which would otherwise
//! create and destroy one OS thread per worker per frame.
//!
//! # Shape
//!
//! * `N` worker threads, created by [`WorkerPool::new`], parked when idle.
//! * One shared FIFO of type-erased jobs behind a `Mutex`, with an atomic
//!   `pending` count beside it so an idle worker can poll for work without the
//!   lock.
//! * Per scope: an outstanding-job counter and the owning thread's handle, in an
//!   `Arc` so a worker can finish its bookkeeping after the scope has returned.
//!
//! The calling thread helps: `for_each_mut` executes `items[0]` directly on the
//! caller, and while waiting at the end of a scope the caller runs any job
//! still in the queue itself, so a frame never waits on a worker's wake-up
//! latency for a job nobody has started, and a pool of zero workers runs
//! everything inline. The pool decides which thread runs a job, never how the
//! slices are grouped into jobs.
//!
//! Parking and waking are `std::thread::park`/`unpark`; every other piece of
//! synchronisation is `std::sync`.
//!
//! # The one `unsafe`, and why it is sound
//!
//! A job borrows the frame's stack (`'scope`), and a persistent thread is
//! `'static`, so the closure has to cross that boundary: it is boxed as
//! `Box<dyn FnOnce() + Send + 'scope>` and its lifetime is erased to `'static`
//! at the one `unsafe` site in this module (`Scope::push_scoped`). The
//! argument is `std::thread::scope`'s:
//!
//! 1. **The scope does not return, and does not unwind past its own frame, until
//!    every job it spawned has completed.** `ScopeData::state` is incremented
//!    at spawn and decremented by the thread that ran the job; `scope` waits for
//!    it to reach zero before returning `f`'s result, and the wait is
//!    unconditional — `f` runs under `catch_unwind`, so a panic in the scope body
//!    also waits, then resumes unwinding. The wait's `Acquire` load against the
//!    worker's `Release` decrement is the happens-before edge that publishes
//!    everything the job wrote to whatever reads it after the scope.
//! 2. **The decrement is the last thing a job does with anything borrowed.** The
//!    user's closure is consumed by its call, so its captures are dropped when it
//!    returns; `for_each_mut` catches panics inside the user closure and drops
//!    any panic payload inside `drop_catching_panic` before the decrement. After
//!    the decrement the thread touches only the `Arc<ScopeData>` it owns, which
//!    is heap, and its own queue.
//! 3. **`'scope` cannot shrink.** `Scope` is invariant in `'scope` (the
//!    `PhantomData<&'scope mut &'scope ()>` marker), and `spawn_detached` demands
//!    `F: 'scope`, so a job cannot capture a local that dies before `f` returns.
//!
//! So the erased `'static` is never relied on: the closure is called, and its
//! captures dropped, strictly before the borrows it holds can end. Panics inside
//! `for_each_mut` are caught and returned as `false`, which the forks map to
//! `ENC_RETURN_UNEXPECTED`; a job spawned directly on an internal scope that
//! panics makes `scope` panic at its end, as `std` does.
//!
//! # Ownership and thread-safety
//!
//! The pool's threads are owned by [`WorkerPool`] and joined in its `Drop`.
//! `WorkerPool` is `Sync` by its fields (atomics, a mutex, thread handles), never
//! by hand, which is what lets `&sWelsEncCtx` — which holds the pool through
//! `pSliceThreading` — cross into worker jobs. `Scope` is `!Sync`/`!Send`:
//! jobs are spawned on the thread that owns the scope, because that is the
//! thread a completing job unparks.
//!
//! # Invariants the encoder relies on
//!
//! * The pool is built by `RequestMtResource`, with `uiThreadBsBufferNum - 1`
//!   background workers (the calling thread executes one slice job directly), only
//!   when `iMultipleThreadIdc > 1`; single-threaded encoding never constructs one.
//! * It lives in `SSliceThreading`, which the context drops at
//!   `WelsUninitEncoderExt`, so the threads end with the encoder and none outlives
//!   it.
//! * A worker panic is caught by `for_each_mut` and leaves the pool usable.

use std::collections::VecDeque;
use std::fmt;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Thread};

/// A job as the queue holds it: type-erased and lifetime-erased; the module header
/// carries the soundness argument for the `'static`.
type Job = ScopedJob<'static>;
type ScopedJob<'a> = Box<dyn FnOnce() + Send + 'a>;

/// A parked worker's mailbox: its thread handle, registered by the worker itself
/// before it first parks, and the flag a producer claims to wake it.
///
/// Cache-line padded (`128` bytes covers both 64-byte x86 and 128-byte ARM64
/// cache lines) to avoid false sharing between adjacent workers' `parked` atomics.
#[repr(align(128))]
struct WorkerSlot {
    thread: OnceLock<Thread>,
    /// `true` while the worker is parked or about to park. A producer that wants
    /// this worker swaps it to `false` and unparks; the worker leaving the park
    /// loop on its own clears it too.
    parked: AtomicBool,
}

/// What the pool's threads and its owner share.
struct Shared {
    queue: Mutex<VecDeque<Job>>,
    /// Jobs pushed and not yet popped. Maintained under `queue`'s lock; read
    /// without it by idle threads polling for work.
    pending: AtomicUsize,
    stop: AtomicBool,
    workers: Vec<WorkerSlot>,
    /// Worker threads that have not yet exited their loop. The `Drop` test reads
    /// it after the join.
    live: AtomicUsize,
    /// Single-slot freelist for reusing `Arc<ScopeData>` across consecutive frames
    /// once all previous workers have dropped their references (`Arc::get_mut`).
    cached_scope: Mutex<Option<Arc<ScopeData>>>,
}

impl Shared {
    fn push(&self, job: Job) {
        {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(job);
            self.pending.fetch_add(1, Ordering::SeqCst);
        }
        self.wake_one();
    }

    fn try_pop(&self) -> Option<Job> {
        if self.pending.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let job = q.pop_front();
        if job.is_some() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
        }
        job
    }

    /// Wakes one parked worker, if there is one.
    ///
    /// No wake-up is lost: the producer increments `pending` then reads `parked`,
    /// the worker sets `parked` then reads `pending`, and all four are `SeqCst`, so
    /// at least one side sees the other's write — either the worker skips the park
    /// or the producer claims and unparks it. An `unpark` before the `park` keeps
    /// its token.
    fn wake_one(&self) {
        for slot in &self.workers {
            if slot.parked.load(Ordering::SeqCst)
                && slot
                    .parked
                    .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            {
                if let Some(t) = slot.thread.get() {
                    t.unpark();
                }
                return;
            }
        }
    }

    /// A worker's idle wait: park until a producer claims this slot, `stop` is
    /// raised, or work shows up.
    fn wait_for_work(&self, slot: &WorkerSlot) {
        let has_work =
            || self.pending.load(Ordering::SeqCst) > 0 || self.stop.load(Ordering::SeqCst);
        // Use an RMW (`swap`) rather than a plain `store` so the store-load barrier
        // against `pending`/`stop` is enforced even under TCG emulators where
        // AArch64 `STLR`+`LDAR` lacks a host store-load fence.
        slot.parked.swap(true, Ordering::SeqCst);
        loop {
            if has_work() {
                slot.parked.store(false, Ordering::SeqCst);
                return;
            }
            thread::park();
            if !slot.parked.load(Ordering::SeqCst) {
                // Claimed by a producer (or by `Drop`); the wake carries no job
                // by itself, the loop above pops one.
                return;
            }
            // A spurious wake-up: still parked, check again.
        }
    }

    fn acquire_scope_data(&self) -> Arc<ScopeData> {
        let cached = self
            .cached_scope
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.take());
        if let Some(mut arc) = cached
            && let Some(data) = Arc::get_mut(&mut arc)
        {
            data.state.store(0, Ordering::Relaxed);
            data.unhandled_panics.store(0, Ordering::Relaxed);
            data.owner = thread::current();
            return arc;
        }
        Arc::new(ScopeData {
            state: AtomicUsize::new(0),
            unhandled_panics: AtomicUsize::new(0),
            owner: thread::current(),
        })
    }

    fn release_scope_data(&self, data: Arc<ScopeData>) {
        if let Ok(mut slot) = self.cached_scope.try_lock()
            && slot.is_none()
        {
            *slot = Some(data);
        }
    }

    fn worker_main(&self, slot: &WorkerSlot) {
        // Registration before the first park. Its readers (`wake_one`, `Drop`)
        // reach it only through an RMW on `parked` that read this thread's own
        // later write of it, which is the edge that makes the handle visible.
        let _ = slot.thread.set(thread::current());
        loop {
            if let Some(job) = self.try_pop() {
                // The job is a `Scope::spawn_detached` wrapper: it catches its own
                // panics and does all the scope bookkeeping, so nothing here can unwind.
                job();
                continue;
            }
            if self.stop.load(Ordering::SeqCst) {
                break;
            }
            self.wait_for_work(slot);
        }
        self.live.fetch_sub(1, Ordering::Release);
    }
}

/// `N` persistent worker threads and the queue that feeds them. See the module
/// header.
pub struct WorkerPool {
    shared: Arc<Shared>,
    threads: Vec<thread::JoinHandle<()>>,
}

impl WorkerPool {
    /// An inline-only pool with 0 worker threads; infallible and spawns no OS threads.
    pub fn empty() -> Self {
        Self {
            shared: Arc::new(Shared {
                queue: Mutex::new(VecDeque::with_capacity(2)),
                pending: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
                workers: Vec::new(),
                live: AtomicUsize::new(0),
                cached_scope: Mutex::new(None),
            }),
            threads: Vec::new(),
        }
    }

    /// A pool of `workers` threads. `0` is valid: every job then runs on the
    /// calling thread. Falls back to an inline 0-worker pool if OS thread
    /// creation fails; [`WorkerPool::try_new`] reports the OS error instead.
    pub fn new(workers: usize) -> Self {
        Self::try_new(workers).unwrap_or_else(|_| Self::empty())
    }

    /// [`WorkerPool::new`], returning the OS error of a failed thread creation.
    /// The threads already created are joined before the error is returned.
    pub fn try_new(workers: usize) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            queue: Mutex::new(VecDeque::with_capacity(workers.max(1) * 2)),
            pending: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            workers: (0..workers)
                .map(|_| WorkerSlot {
                    thread: OnceLock::new(),
                    parked: AtomicBool::new(false),
                })
                .collect(),
            live: AtomicUsize::new(workers),
            cached_scope: Mutex::new(None),
        });
        let mut pool = Self {
            shared,
            threads: Vec::with_capacity(workers),
        };
        for k in 0..workers {
            let shared = Arc::clone(&pool.shared);
            let spawned = thread::Builder::new()
                .name(format!("openh264-enc-{k}"))
                .spawn(move || shared.worker_main(&shared.workers[k]));
            match spawned {
                Ok(h) => pool.threads.push(h),
                Err(e) => {
                    // The slots past `k` never got a thread; `live` counts only
                    // the ones that did, so the drop's join is exact.
                    pool.shared.live.fetch_sub(workers - k, Ordering::Release);
                    drop(pool);
                    return Err(e);
                }
            }
        }
        Ok(pool)
    }

    /// How many worker threads the pool owns.
    #[cfg(test)]
    pub(crate) fn workers(&self) -> usize {
        self.threads.len()
    }

    /// Runs `f` with a scope; every job spawned on it has finished when this
    /// returns, whether `f` returned or panicked.
    ///
    /// Jobs may borrow anything that outlives `'env`, and `'scope` is invariant
    /// so it cannot be shrunk to outlive a local of `f`. Scopes may nest — `f`
    /// may open another scope on the same pool, and so may a job — because the
    /// calling thread helps with queued jobs while it waits, so an inner scope
    /// never waits on a worker that is itself waiting.
    ///
    /// # Panics
    /// Resumes a panic of `f` after waiting for the jobs; resumes unwind with
    /// "a job spawned on the worker pool panicked" if a job panicked, as
    /// `std::thread::scope` does.
    #[track_caller]
    fn scope<'env, F, R>(&'env self, f: F) -> R
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
    {
        let data = self.shared.acquire_scope_data();
        let result = {
            let scope = Scope {
                shared: &self.shared,
                data: Arc::clone(&data),
                scope: PhantomData,
                env: PhantomData,
                not_sync: PhantomData,
            };

            // `f` under `catch_unwind` so that the wait below runs on the panic path
            // too: the frame's locals die when this function unwinds, and a job may
            // still be borrowing them.
            let res = catch_unwind(AssertUnwindSafe(|| f(&scope)));

            // The wait, on both paths: what makes the erased `'static` in
            // `spawn_detached` sound (module header, point 1).
            scope.wait_all();
            res
        };

        let unhandled = data.unhandled_panics.load(Ordering::Relaxed);
        self.shared.release_scope_data(data);

        match result {
            Err(e) => resume_unwind(e),
            Ok(_) if unhandled != 0 => {
                resume_unwind(Box::new("a job spawned on the worker pool panicked"))
            }
            Ok(r) => r,
        }
    }

    /// Runs `f` on every element of `items` in parallel, executing `items[0]`
    /// directly on the calling thread while background workers execute `items[1..]`.
    ///
    /// Panics inside any job are caught and reported via the return value (`true`
    /// if all jobs succeeded, `false` if any panicked). When `items.len() <= 1`,
    /// no pool synchronization or heap allocation occurs.
    #[must_use]
    pub fn for_each_mut<T, F>(&self, items: &mut [T], f: F) -> bool
    where
        T: Send,
        F: Fn(&mut T) + Sync,
    {
        let Some((first, rest)) = items.split_first_mut() else {
            return true;
        };
        if rest.is_empty() {
            return match catch_unwind(AssertUnwindSafe(|| f(first))) {
                Ok(()) => true,
                Err(payload) => {
                    drop_catching_panic(payload);
                    false
                }
            };
        }
        let panicked = AtomicBool::new(false);
        let f_ref = &f;
        let panicked_ref = &panicked;
        self.scope(|s| {
            for item in rest.iter_mut() {
                s.spawn_detached(move || {
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f_ref(item))) {
                        panicked_ref.store(true, Ordering::Release);
                        drop_catching_panic(payload);
                    }
                });
            }
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f_ref(first))) {
                panicked_ref.store(true, Ordering::Release);
                drop_catching_panic(payload);
            }
        });
        !panicked.load(Ordering::Acquire)
    }

    /// The shared block, for the tests that watch the threads exit.
    #[cfg(test)]
    fn shared_for_tests(&self) -> Arc<Shared> {
        Arc::clone(&self.shared)
    }
}

impl Drop for WorkerPool {
    /// Raises `stop`, wakes every worker and joins them. No scope can be live
    /// here — `scope` borrows the pool for its whole duration — so the queue is
    /// empty and each worker exits at the top of its loop.
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        for slot in &self.shared.workers {
            // A `swap`, not a `store`: the read half of the RMW is what
            // synchronises with the worker's own write of `parked`, and through it
            // with the registration of `thread` before that write. A plain store
            // has no read, so the handle could read as unset here and the worker
            // would stay parked. A worker that has not parked yet reads `stop`
            // (`SeqCst`, stored above) before it would.
            let was_parked = slot.parked.swap(false, Ordering::SeqCst);
            if let Some(t) = slot.thread.get() {
                t.unpark();
            } else {
                debug_assert!(!was_parked, "a parked worker has registered its thread");
            }
        }
        for h in self.threads.drain(..) {
            // A worker cannot panic out of its loop (jobs catch their own), so
            // `Err` here would be a bug in this module, not something to act on
            // during a drop.
            let _ = h.join();
        }
    }
}

impl fmt::Debug for WorkerPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerPool")
            .field("workers", &self.threads.len())
            .field("pending", &self.shared.pending.load(Ordering::Relaxed))
            .finish()
    }
}

/// High bit of [`ScopeData::state`]: set while the owning thread is parked in
/// [`Scope::wait_all`]. Packing count and waiter flag into one atomic word gives
/// a single total modification order (`fetch_sub` vs `fetch_or`) with zero
/// missed wakeups and only one `unpark()` from the final completing worker.
const WAITING_ALL_BIT: usize = 1usize << (usize::BITS - 1);
const RUNNING_MASK: usize = !WAITING_ALL_BIT;

/// One scope's bookkeeping, `Arc`-owned so a job can finish its decrement after
/// `scope` has returned.
struct ScopeData {
    /// Low bits: jobs spawned and not yet completed (`RUNNING_MASK`).
    /// High bit (`WAITING_ALL_BIT`): set while the owner is parked in `wait_all`.
    state: AtomicUsize,
    /// Jobs spawned directly on the scope that panicked.
    unhandled_panics: AtomicUsize,
    /// The thread that called `scope`, unparked only when waiting.
    owner: Thread,
}

/// A scope to spawn jobs in. See `WorkerPool::scope`.
struct Scope<'scope, 'env: 'scope> {
    shared: &'env Arc<Shared>,
    data: Arc<ScopeData>,
    /// Invariance over `'scope`: without it a job could spawn a job borrowing one
    /// of its own locals.
    scope: PhantomData<&'scope mut &'scope ()>,
    env: PhantomData<&'env mut &'env ()>,
    /// `!Sync` (and `!Send`): jobs are spawned on the owning thread,
    /// the one a completing job unparks.
    not_sync: PhantomData<*mut ()>,
}

/// Aborts the process if dropped during an unwind instead of being disarmed with
/// [`std::mem::forget`]. Guards sections whose invariants (`Scope::wait_all`
/// reaching `RUNNING_MASK == 0`, or a job wrapper decrementing `ScopeData::state`)
/// must hold unconditionally for `'scope` lifetime erasure to remain sound.
struct AbortOnUnwind;

impl Drop for AbortOnUnwind {
    fn drop(&mut self) {
        std::process::abort();
    }
}

/// Rolls back a pre-enqueue `ScopeData::state` increment if boxing or pushing a
/// job unwinds before the job enters the queue.
struct RollbackRunning<'a>(&'a ScopeData);

impl Drop for RollbackRunning<'_> {
    fn drop(&mut self) {
        let prev = self.0.state.fetch_sub(1, Ordering::AcqRel);
        if prev == (1 | WAITING_ALL_BIT) {
            self.0.owner.unpark();
        }
    }
}

/// Drops `value` inside `catch_unwind`.
/// If dropping a panic payload also panics, it unwinds into the caller's
/// [`AbortOnUnwind`] guard rather than escaping the job wrapper.
fn drop_catching_panic<T>(value: T) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(move || drop(value))) {
        let _ = catch_unwind(AssertUnwindSafe(move || drop(payload)));
    }
}

impl<'scope, 'env> Scope<'scope, 'env> {
    /// Erases `'scope` to `'static` and enqueues `wrapper`. The sole `unsafe` site
    /// in this module — see the module header for the soundness argument.
    fn push_scoped<F>(&'scope self, wrapper: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        let boxed: ScopedJob<'scope> = Box::new(wrapper);
        // SAFETY: lifetime erasure only — the same trait object with `'scope` read
        // as `'static`, an identical fat-pointer layout. Sound because the closure
        // is called, and every capture dropped, before `'scope` can end: `scope`
        // waits for `ScopeData::state` (`RUNNING_MASK`) to reach zero on both its
        // return and its unwind path (guarded by `AbortOnUnwind`), and
        // `spawn_detached` decrements `state` only after the user's closure has
        // been consumed and any panic payload dropped (catching panicking drops
        // and aborting on any escape). See the module header.
        #[allow(unsafe_code)]
        let job: Job = unsafe { std::mem::transmute::<ScopedJob<'scope>, Job>(boxed) };
        self.shared.push(job);
    }

    /// Spawns a job synchronized solely by `Scope::wait_all()`. Used by
    /// [`WorkerPool::for_each_mut`].
    fn spawn_detached<F>(&'scope self, f: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        let data = Arc::clone(&self.data);
        self.data.state.fetch_add(1, Ordering::Relaxed);
        let rollback = RollbackRunning(&self.data);

        self.push_scoped(move || {
            let no_unwind = AbortOnUnwind;
            if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
                data.unhandled_panics.fetch_add(1, Ordering::Relaxed);
                drop_catching_panic(payload);
            }
            let prev = data.state.fetch_sub(1, Ordering::AcqRel);
            if prev == (1 | WAITING_ALL_BIT) {
                data.owner.unpark();
            }
            std::mem::forget(no_unwind);
        });
        std::mem::forget(rollback);
    }

    /// Waits until every job of this scope has completed, running queued ones on
    /// this thread meanwhile.
    fn wait_all(&self) {
        // Unwinding out of `wait_all()` before `RUNNING_MASK` reaches zero would
        // let `'scope` end while background workers still hold erased borrows
        // into the caller's stack. Abort on any unwind here, as `std::thread::scope`
        // does.
        let no_unwind = AbortOnUnwind;
        loop {
            if (self.data.state.load(Ordering::Acquire) & RUNNING_MASK) == 0 {
                break;
            }
            if let Some(job) = self.shared.try_pop() {
                job();
                continue;
            }
            let prev = self.data.state.fetch_or(WAITING_ALL_BIT, Ordering::AcqRel);
            if (prev & RUNNING_MASK) != 0 {
                while (self.data.state.load(Ordering::Acquire) & RUNNING_MASK) != 0 {
                    thread::park();
                }
            }
            self.data.state.fetch_and(RUNNING_MASK, Ordering::Relaxed);
            break;
        }
        std::mem::forget(no_unwind);
    }
}

impl fmt::Debug for Scope<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scope")
            .field(
                "running",
                &(self.data.state.load(Ordering::Relaxed) & RUNNING_MASK),
            )
            .field(
                "unhandled_panics",
                &self.data.unhandled_panics.load(Ordering::Relaxed),
            )
            .finish()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod miri_tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    /// Jobs borrow the frame's locals — a `Vec` and a counter — and their writes
    /// are visible after the scope. Repeated so the drop of the locals after each
    /// scope is checked against a job that might still hold them.
    #[test]
    fn jobs_borrow_locals_and_publish_their_writes() {
        #[cfg(miri)]
        const ROUNDS: u32 = 8;
        #[cfg(not(miri))]
        const ROUNDS: u32 = 200;
        let pool = WorkerPool::new(3);
        for round in 0..ROUNDS {
            let input: Vec<u32> = (0..16).map(|i| i + round).collect();
            let mut output = [0u32; 16];
            let hits = AtomicU32::new(0);
            pool.scope(|s| {
                for (k, out) in output.chunks_mut(4).enumerate() {
                    let input = &input;
                    let hits = &hits;
                    s.spawn_detached(move || {
                        for (j, o) in out.iter_mut().enumerate() {
                            *o = input[k * 4 + j] * 2;
                        }
                        hits.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
            assert_eq!(hits.load(Ordering::Relaxed), 4);
            assert!(output.iter().zip(&input).all(|(o, i)| *o == i * 2));
        }
    }

    /// A job that panicked makes the scope panic at its end — `std::thread::scope`'s
    /// rule — and the pool is still usable after.
    #[test]
    #[cfg(panic = "unwind")]
    fn an_unjoined_panic_surfaces_at_the_end_of_the_scope() {
        let pool = WorkerPool::new(1);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|s| {
                s.spawn_detached(|| panic!("dropped on the floor"));
            })
        }));
        let payload = r.expect_err("the scope must panic");
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("a job spawned on the worker pool panicked")
        );
        let mut check = [4u32];
        assert!(pool.for_each_mut(&mut check, |x| *x += 1));
        assert_eq!(check, [5]);
    }

    /// A panic in the scope body with a job in flight: the scope must not unwind
    /// until that job has finished, because the job borrows the body's frame.
    #[test]
    #[cfg(panic = "unwind")]
    fn a_panic_in_the_scope_body_still_waits_for_the_jobs() {
        let pool = WorkerPool::new(2);
        let finished = AtomicBool::new(false);
        let gate = Barrier::new(2);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|s| {
                s.spawn_detached(|| {
                    gate.wait();
                    // Long enough that an unwinding scope which did not wait would
                    // have returned by now.
                    thread::sleep(Duration::from_millis(50));
                    finished.store(true, Ordering::Release);
                });
                gate.wait();
                panic!("body failed with a job running");
            });
        }));
        assert!(r.is_err());
        assert!(
            finished.load(Ordering::Acquire),
            "scope unwound before its job completed"
        );
    }

    /// Scopes nest on the same thread: the inner scope's jobs run while the
    /// outer scope's are outstanding, and both complete.
    #[test]
    fn scopes_nest_from_the_same_thread() {
        let pool = WorkerPool::new(2);
        let outer_hits = AtomicU32::new(0);
        let inner_sum = pool.scope(|s| {
            for _ in 0..3 {
                s.spawn_detached(|| {
                    outer_hits.fetch_add(1, Ordering::Relaxed);
                });
            }
            let acc = AtomicU32::new(0);
            pool.scope(|inner| {
                let acc = &acc;
                for k in 0..4u32 {
                    inner.spawn_detached(move || {
                        acc.fetch_add(k * k, Ordering::Relaxed);
                    });
                }
            });
            acc.load(Ordering::Relaxed)
        });
        assert_eq!(inner_sum, 0 + 1 + 4 + 9);
        assert_eq!(outer_hits.load(Ordering::Relaxed), 3);
    }

    /// A job may itself open a scope on the pool (the pool is `Sync`): with one
    /// worker, that worker owns the inner scope and helps with its jobs, so this
    /// cannot deadlock.
    #[test]
    fn a_job_may_open_a_nested_scope_on_the_pool() {
        let pool = WorkerPool::new(1);
        let total = AtomicU32::new(0);
        pool.scope(|s| {
            let pool = &pool;
            let total = &total;
            s.spawn_detached(move || {
                let inner_sum = AtomicU32::new(0);
                pool.scope(|inner| {
                    inner.spawn_detached(|| {
                        inner_sum.fetch_add(20, Ordering::Relaxed);
                    });
                    inner.spawn_detached(|| {
                        inner_sum.fetch_add(22, Ordering::Relaxed);
                    });
                });
                total.store(inner_sum.load(Ordering::Relaxed), Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 42);
    }

    /// The calling thread helps: with one worker blocked in job A until job B has
    /// run, `wait_all` runs B on the caller. Without helping this test hangs.
    #[test]
    fn the_caller_runs_queued_jobs_while_it_waits() {
        let pool = WorkerPool::new(1);
        let b_done = AtomicBool::new(false);
        let a_started = Barrier::new(2);
        let a_ran_on = Mutex::new(None);
        let b_ran_on = Mutex::new(None);
        pool.scope(|s| {
            s.spawn_detached(|| {
                *a_ran_on.lock().unwrap() = thread::current().name().map(str::to_owned);
                a_started.wait();
                while !b_done.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            });
            a_started.wait();
            s.spawn_detached(|| {
                *b_ran_on.lock().unwrap() = thread::current().name().map(str::to_owned);
                b_done.store(true, Ordering::Release);
            });
        });
        assert_eq!(
            a_ran_on.lock().unwrap().as_deref(),
            Some("openh264-enc-0"),
            "job A must have run on worker 0"
        );
        assert_ne!(
            b_ran_on.lock().unwrap().as_deref(),
            Some("openh264-enc-0"),
            "the only worker was busy in A, so B must have run on the caller"
        );
    }

    /// More jobs than workers, and their results in item order.
    #[test]
    fn more_jobs_than_workers() {
        #[cfg(miri)]
        const N: usize = 24;
        #[cfg(not(miri))]
        const N: usize = 200;
        let pool = WorkerPool::new(2);
        let mut results: Vec<usize> = (0..N).collect();
        assert!(pool.for_each_mut(&mut results, |k| *k *= 3));
        assert_eq!(results, (0..N).map(|k| k * 3).collect::<Vec<_>>());
    }

    /// A scope with no jobs returns at once with `f`'s value.
    #[test]
    fn zero_jobs() {
        let pool = WorkerPool::new(2);
        assert_eq!(pool.scope(|_| 17), 17);
    }

    /// A pool with no workers runs everything on the calling thread.
    #[test]
    fn zero_workers_run_inline() {
        let pool = WorkerPool::new(0);
        assert_eq!(pool.workers(), 0);
        let me = thread::current().id();
        let mut ids: [Option<thread::ThreadId>; 3] = [None; 3];
        assert!(pool.for_each_mut(&mut ids, |slot| *slot = Some(thread::current().id())));
        assert!(ids.iter().all(|id| *id == Some(me)));
    }

    /// Jobs must not be re-run or lost across many small scopes — the encoder's
    /// shape, one `for_each_mut` per frame.
    #[test]
    fn many_frames_of_four_jobs() {
        #[cfg(miri)]
        const FRAMES: u64 = 16;
        #[cfg(not(miri))]
        const FRAMES: u64 = 2000;
        let pool = WorkerPool::new(4);
        let mut acc = 0u64;
        for frame in 0..FRAMES {
            let bufs: Vec<Vec<u64>> = (0..4).map(|k| vec![frame + k; 8]).collect();
            let mut sums = [0u64; 4];
            let mut items: Vec<_> = bufs.iter().zip(sums.iter_mut()).collect();
            assert!(pool.for_each_mut(&mut items, |(b, out)| **out = b.iter().sum::<u64>()));
            let sum: u64 = sums.into_iter().sum();
            assert_eq!(sum, (0..4).map(|k| (frame + k) * 8).sum::<u64>());
            acc += sum;
        }
        assert!(acc > 0);
    }

    /// `Drop` joins the threads: the counter each worker decrements on exit reads
    /// zero afterwards, and it is read through the shared block that outlives the
    /// pool.
    #[test]
    fn dropping_the_pool_ends_its_threads() {
        let pool = WorkerPool::new(3);
        let shared = pool.shared_for_tests();
        assert_eq!(shared.live.load(Ordering::Acquire), 3);
        // Park the workers first, so the drop has to wake them.
        pool.scope(|s| {
            s.spawn_detached(|| {});
        });
        thread::sleep(Duration::from_millis(5));
        drop(pool);
        assert_eq!(shared.live.load(Ordering::Acquire), 0);
        assert!(shared.stop.load(Ordering::Acquire));
        assert_eq!(shared.pending.load(Ordering::Acquire), 0);
    }

    /// The pool is `Sync` (the context that holds it crosses into worker jobs as
    /// `&sWelsEncCtx`), and `Send`.
    #[test]
    fn the_pool_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<WorkerPool>();
    }

    /// `WorkerSlot` is cache-line aligned to prevent false sharing between adjacent
    /// workers' `parked` atomics.
    #[test]
    fn worker_slot_is_cache_line_padded() {
        assert!(align_of::<WorkerSlot>() >= 64);
        assert!(size_of::<WorkerSlot>() >= 128);
    }

    /// `for_each_mut` runs `items[0]` inline on the calling thread while the `N - 1`
    /// background workers run `items[1..]` concurrently.
    #[test]
    fn for_each_mut_runs_first_inline_and_rest_on_workers() {
        let pool = WorkerPool::new(3);
        let caller = thread::current().id();
        let gate = Barrier::new(4);
        let mut slots: [(usize, Option<thread::ThreadId>); 4] =
            [(0, None), (1, None), (2, None), (3, None)];
        let ok = pool.for_each_mut(&mut slots, |(idx, tid)| {
            // All 4 items must reach the barrier concurrently (1 caller + 3 workers).
            gate.wait();
            *tid = Some(thread::current().id());
            *idx = (*idx + 1) * 10;
        });
        assert!(ok);
        assert_eq!(slots[0].0, 10);
        assert_eq!(slots[0].1, Some(caller), "items[0] must run on the caller");
        for (k, (val, tid)) in slots[1..].iter().enumerate() {
            assert_eq!(*val, (k + 2) * 10);
            assert_ne!(
                *tid,
                Some(caller),
                "background item {} must run on a worker thread",
                k + 1
            );
        }
    }

    /// Empty and single-element batches run inline with no pool wakeup.
    #[test]
    fn for_each_mut_handles_empty_and_single_inline() {
        let pool = WorkerPool::new(2);
        let mut empty: [u32; 0] = [];
        assert!(pool.for_each_mut(&mut empty, |x| *x += 1));

        let caller = thread::current().id();
        let mut one = [(0u32, None)];
        assert!(pool.for_each_mut(&mut one, |(v, tid)| {
            *v = 77;
            *tid = Some(thread::current().id());
        }));
        assert_eq!(one[0], (77, Some(caller)));
    }

    /// Panics inside `for_each_mut` (on either caller or worker) are caught and
    /// reported as `false`, leaving the pool healthy.
    #[test]
    #[cfg(panic = "unwind")]
    fn for_each_mut_catches_panics_and_leaves_pool_usable() {
        let pool = WorkerPool::new(2);
        let mut items = [0u32, 1, 2];
        let ok = pool.for_each_mut(&mut items, |x| {
            if *x == 1 {
                panic!("worker failure");
            }
            *x += 10;
        });
        assert!(!ok);
        assert_eq!(items[0], 10);
        assert_eq!(items[2], 12);

        let mut items2 = [0u32, 1, 2];
        let ok2 = pool.for_each_mut(&mut items2, |x| {
            if *x == 0 {
                panic!("caller failure");
            }
            *x += 20;
        });
        assert!(!ok2);
        assert_eq!(items2[1], 21);
        assert_eq!(items2[2], 22);

        // Pool remains fully operational afterwards.
        let mut items3 = [1u32, 2, 3];
        assert!(pool.for_each_mut(&mut items3, |x| *x *= 3));
        assert_eq!(items3, [3, 6, 9]);
    }

    /// Consecutive scopes reuse the cached `Arc<ScopeData>` allocation once the
    /// previous scope's workers have dropped their references.
    #[test]
    fn consecutive_scopes_reuse_cached_scope_data() {
        let pool = WorkerPool::new(1);
        let shared = pool.shared_for_tests();
        let mut ptrs = Vec::new();
        for _ in 0..8 {
            let p = pool.scope(|s| {
                let ptr = Arc::as_ptr(&s.data) as usize;
                s.spawn_detached(|| {});
                ptr
            });
            ptrs.push(p);
            // Wait deterministically until the worker drops its `Arc<ScopeData>`
            // clone so the cached slot has sole ownership before the next scope
            // acquires it.
            while shared
                .cached_scope
                .lock()
                .unwrap()
                .as_mut()
                .is_some_and(|arc| Arc::get_mut(arc).is_none())
            {
                thread::yield_now();
            }
        }
        assert!(
            ptrs.windows(2).all(|w| w[0] == w[1]),
            "expected Arc<ScopeData> reuse across consecutive scopes, saw {ptrs:?}"
        );
    }

    /// A panic whose payload itself panics in `Drop` must not kill workers,
    /// deadlock `wait_all()`, or unwind past running siblings in `scope()` or
    /// `for_each_mut()`.
    #[test]
    #[cfg(panic = "unwind")]
    fn panicking_drop_of_panic_payload_is_contained() {
        struct BombPayload;
        impl Drop for BombPayload {
            fn drop(&mut self) {
                panic!("payload drop boom");
            }
        }

        for workers in [0usize, 2] {
            let pool = WorkerPool::new(workers);
            let shared = pool.shared_for_tests();
            let sibling_done = AtomicBool::new(false);

            // 1. `for_each_mut` (exercises both `spawn_detached` and inline caller).
            let mut items = [0u32, 1, 2];
            let ok = pool.for_each_mut(&mut items, |x| {
                if *x == 1 {
                    std::panic::panic_any(BombPayload);
                }
                if *x == 2 && workers > 0 {
                    thread::sleep(Duration::from_millis(5));
                }
                *x += 10;
            });
            assert!(!ok);
            assert_eq!(items[0], 10);
            assert_eq!(items[2], 12);
            assert_eq!(shared.live.load(Ordering::Acquire), workers);

            // Single-item inline `for_each_mut`.
            let mut one = [1u32];
            assert!(!pool.for_each_mut(&mut one, |_| std::panic::panic_any(BombPayload)));

            // 2. `scope` with `spawn_detached` and a `BombPayload`.
            let res = catch_unwind(AssertUnwindSafe(|| {
                pool.scope(|s| {
                    s.spawn_detached(|| std::panic::panic_any(BombPayload));
                    s.spawn_detached(|| {
                        if workers > 0 {
                            thread::sleep(Duration::from_millis(5));
                        }
                        sibling_done.store(true, Ordering::Release);
                    });
                });
            }));
            assert!(res.is_err());
            assert!(sibling_done.load(Ordering::Acquire));
            assert_eq!(shared.live.load(Ordering::Acquire), workers);

            // Pool remains healthy.
            let mut check = [1u32, 2, 3];
            assert!(pool.for_each_mut(&mut check, |x| *x *= 2));
            assert_eq!(check, [2, 4, 6]);
        }
    }
}
