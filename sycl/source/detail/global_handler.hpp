//==--------- global_handler.hpp --- Global objects handler ----------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <sycl/detail/spinlock.hpp>
#include <sycl/detail/util.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace sycl {
inline namespace _V1 {
namespace detail {
class platform_impl;
class context_impl;
class Scheduler;
class ProgramManager;
class jit_compiler;
class Sync;
class adapter_impl;
class ods_target_list;
class XPTIRegistry;
class ThreadPool;

/// Wrapper class for global data structures with non-trivial destructors.
///
/// As user code can call SYCL Runtime functions from destructor of global
/// objects, it is not safe for the runtime library to have global objects with
/// non-trivial destructors. Such destructors can be called any time after
/// exiting main, which may result in user application crashes. Instead,
/// complex global objects must be wrapped into GlobalHandler. Its instance
/// is stored on heap, and deallocated when the runtime library is being
/// unloaded.
///
/// There's no need to store trivial globals here, as no code for their
/// construction or destruction is generated anyway.
class GlobalHandler {
public:
  class SchedulerAccess {
  public:
    SchedulerAccess() = default;
    SchedulerAccess(const SchedulerAccess &) = delete;
    SchedulerAccess &operator=(const SchedulerAccess &) = delete;
    ~SchedulerAccess();

    Scheduler *get() const noexcept { return MScheduler; }

  private:
    friend class GlobalHandler;
    explicit SchedulerAccess(Scheduler *Sched) : MScheduler(Sched) {}

    Scheduler *MScheduler = nullptr;
  };

  static bool isInstanceAlive() { return RTGlobalObjHandler != nullptr; }
  /// \return a reference to a GlobalHandler singleton instance. The reference
  /// is valid as long as runtime library is loaded (i.e. until `DllMain` or
  /// `__attribute__((destructor))` is called).
  static GlobalHandler &instance() { return *RTGlobalObjHandler; }

  GlobalHandler(const GlobalHandler &) = delete;
  GlobalHandler(GlobalHandler &&) = delete;
  GlobalHandler &operator=(const GlobalHandler &) = delete;

  void registerSchedulerUsage(bool ModifyCounter = true);
  Scheduler &getScheduler();
  bool isSchedulerAlive() const;
  /// \return the Scheduler if it has been created, nullptr otherwise. Unlike
  /// getScheduler(), takes no lock and never creates the Scheduler. The
  /// returned access object keeps the Scheduler alive until it is destroyed.
  static SchedulerAccess getSchedulerAccess() noexcept;
  ProgramManager &getProgramManager();
  jit_compiler &getJITCompiler();
  Sync &getSync();
  std::vector<std::shared_ptr<platform_impl>> &getPlatformCache();

  std::unordered_map<platform_impl *, std::shared_ptr<context_impl>> &
  getPlatformToDefaultContextCache();

  std::mutex &getPlatformToDefaultContextCacheMutex();
  std::mutex &getPlatformMapMutex();
  std::mutex &getFilterMutex();
  std::vector<adapter_impl *> &getAdapters();
  ods_target_list &getOneapiDeviceSelectorTargets(const std::string &InitValue);
  XPTIRegistry &getXPTIRegistry();
  ThreadPool &getHostTaskThreadPool();
  static void registerStaticVarShutdownHandler();

  /// Returns true once shutdown_early() has begun tearing the runtime down.
  /// From then on the backends may already be destroying their own static
  /// state, so new commands must not be submitted. Safe to call at any time,
  /// including after the GlobalHandler itself has been destroyed.
  static bool isShutdownStarted() noexcept;

  /// Throws a sycl::exception with the errc::runtime error code if
  /// isShutdownStarted(). Used to refuse the creation of contexts and queues
  /// and the submission of commands while the runtime is shutting down.
  static void throwIfShutdownStarted();

  bool isOkToDefer() const;
  void endDeferredRelease();
  void unloadAdapters();
  void releaseDefaultContexts();
  void drainThreadPool();
  /// Waits for in-flight host tasks and releases the scheduler's resources.
  ///
  /// \param Blocking determines whether to wait for in-flight host tasks.
  /// \param IsShutdown must be set when called during library unload or process
  /// termination.
  void prepareSchedulerToRelease(bool Blocking, bool IsShutdown = false);

  void TraceEventXPTI(const char *Message);

  // For testing purposes only
  void attachScheduler(Scheduler *Scheduler);

  // Used in SYCL unit tests to reset the GlobalHandler instance.
  static void resetGlobalHandler() {
    stopSchedulerAccess();
    MSchedulerPtr.store(nullptr, std::memory_order_release);
    MSchedulerAccessState.store(0, std::memory_order_release);
    RTGlobalObjHandler = new GlobalHandler();
  };

  // Used in SYCL unit tests to simulate runtime teardown; pair with
  // restoreGlobalHandler().
  static GlobalHandler *detachGlobalHandler() {
    stopSchedulerAccess();
    MSchedulerPtr.store(nullptr, std::memory_order_release);
    GlobalHandler *Old = RTGlobalObjHandler;
    RTGlobalObjHandler = nullptr;
    return Old;
  }
  static void restoreGlobalHandler(GlobalHandler *Handler) {
    RTGlobalObjHandler = Handler;
    MSchedulerPtr.store(Handler && Handler->MScheduler.Inst
                            ? Handler->MScheduler.Inst.get()
                            : nullptr,
                        std::memory_order_release);
    MSchedulerAccessState.store(0, std::memory_order_release);
  }

private:
  // Constructor and destructor are declared out-of-line to allow incomplete
  // types as template arguments to unique_ptr.
  GlobalHandler();
  ~GlobalHandler();

  bool OkToDefer = true;

  friend void shutdown_early(bool);
  friend void shutdown_late();
#ifdef _WIN32
  friend void mark_process_terminating() noexcept;
#endif
  friend class ObjectUsageCounter;
  static SpinLock MSyclGlobalHandlerProtector;
  static std::atomic<bool> MShutdownStarted;

  template <typename T> struct InstWithLock {
    std::unique_ptr<T> Inst;
    SpinLock Lock;
  };

#ifdef _WIN32
  static bool winEarlyExitCheck(bool);
#endif

  template <typename T, typename... Types>
  T &getOrCreate(InstWithLock<T> &IWL, Types &&...Args);

  static void releaseSchedulerAccess() noexcept;
  static void stopSchedulerAccess(bool WaitForAccess = true) noexcept;

  InstWithLock<Scheduler> MScheduler;
  // Mirror of MScheduler.Inst for lock-free readers. Published with release
  // semantics once the Scheduler is fully constructed and cleared before it is
  // destroyed.
  static std::atomic<Scheduler *> MSchedulerPtr;
  // The high bit prevents new accesses during shutdown; the remaining bits
  // count accesses that must finish before the Scheduler can be destroyed.
  static std::atomic<uint64_t> MSchedulerAccessState;
  InstWithLock<ProgramManager> MProgramManager;
  InstWithLock<jit_compiler> MJITCompiler;
  InstWithLock<Sync> MSync;
  InstWithLock<std::vector<std::shared_ptr<platform_impl>>> MPlatformCache;
  InstWithLock<
      std::unordered_map<platform_impl *, std::shared_ptr<context_impl>>>
      MPlatformToDefaultContextCache;
  InstWithLock<std::mutex> MPlatformToDefaultContextCacheMutex;
  InstWithLock<std::mutex> MPlatformMapMutex;
  InstWithLock<std::mutex> MFilterMutex;
  InstWithLock<std::vector<adapter_impl *>> MAdapters;
  InstWithLock<ods_target_list> MOneapiDeviceSelectorTargets;
  InstWithLock<XPTIRegistry> MXPTIRegistry;
  // Thread pool for host task and event callbacks execution
  InstWithLock<ThreadPool> MHostTaskThreadPool;

  static GlobalHandler *RTGlobalObjHandler;
};

} // namespace detail
} // namespace _V1
} // namespace sycl
