//===-- scheduler.cpp - SYCL Scheduler --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <detail/scheduler/scheduler.hpp>

#include <detail/global_handler.hpp>
#include <detail/graph/graph_impl.hpp>
#include <detail/graph/node_impl.hpp>
#include <detail/jit_compiler.hpp>
#include <detail/queue_impl.hpp>
#include <detail/stream_impl.hpp>
#include <detail/sycl_mem_obj_i.hpp>
#include <sycl/device_selector.hpp>
#include <sycl/feature_test.hpp>

#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace sycl {
inline namespace _V1 {
namespace detail {

bool Scheduler::checkLeavesCompletion(MemObjRecord *Record) {
  for (Command *Cmd : Record->MReadLeaves) {
    if (!(Cmd->getType() == detail::Command::ALLOCA ||
          Cmd->getType() == detail::Command::ALLOCA_SUB_BUF) &&
        !Cmd->getEvent()->isCompleted())
      return false;
  }
  for (Command *Cmd : Record->MWriteLeaves) {
    if (!(Cmd->getType() == detail::Command::ALLOCA ||
          Cmd->getType() == detail::Command::ALLOCA_SUB_BUF) &&
        !Cmd->getEvent()->isCompleted())
      return false;
  }
  return true;
}

void Scheduler::waitForRecordToFinish(MemObjRecord *Record,
                                      ReadLockT &GraphReadLock) {
#ifdef XPTI_ENABLE_INSTRUMENTATION
  // Will contain the list of dependencies for the Release Command
  std::set<Command *> DepCommands;
#endif
  std::vector<Command *> ToCleanUp;
  for (Command *Cmd : Record->MReadLeaves) {
    if (Cmd->MEnqueueStatus == EnqueueResultT::SyclEnqueueFailed)
      continue;

    EnqueueResultT Res;
    bool Enqueued =
        GraphProcessor::enqueueCommand(Cmd, GraphReadLock, Res, ToCleanUp, Cmd);
    if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
      throw exception(make_error_code(errc::runtime),
                      "Enqueue process failed.");
#ifdef XPTI_ENABLE_INSTRUMENTATION
    // Capture the dependencies
    DepCommands.insert(Cmd);
#endif
    GraphProcessor::waitForEvent(*Cmd->getEvent(), GraphReadLock, ToCleanUp);
  }
  for (Command *Cmd : Record->MWriteLeaves) {
    if (Cmd->MEnqueueStatus == EnqueueResultT::SyclEnqueueFailed)
      continue;

    EnqueueResultT Res;
    bool Enqueued =
        GraphProcessor::enqueueCommand(Cmd, GraphReadLock, Res, ToCleanUp, Cmd);
    if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
      throw exception(make_error_code(errc::runtime),
                      "Enqueue process failed.");
#ifdef XPTI_ENABLE_INSTRUMENTATION
    DepCommands.insert(Cmd);
#endif
    GraphProcessor::waitForEvent(*Cmd->getEvent(), GraphReadLock, ToCleanUp);
  }
  for (AllocaCommandBase *AllocaCmd : Record->MAllocaCommands) {
    Command *ReleaseCmd = AllocaCmd->getReleaseCmd();
    EnqueueResultT Res;
    bool Enqueued = GraphProcessor::enqueueCommand(ReleaseCmd, GraphReadLock,
                                                   Res, ToCleanUp, ReleaseCmd);
    if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
      throw exception(make_error_code(errc::runtime),
                      "Enqueue process failed.");
#ifdef XPTI_ENABLE_INSTRUMENTATION
    // Report these dependencies to the Command so these dependencies can be
    // reported as edges
    ReleaseCmd->resolveReleaseDependencies(DepCommands);
#endif
    GraphProcessor::waitForEvent(*ReleaseCmd->getEvent(), GraphReadLock,
                                 ToCleanUp);
  }
}

EventImplPtr Scheduler::addCG(
    std::unique_ptr<detail::CG> CommandGroup, queue_impl &Queue,
    bool EventNeeded, ur_exp_command_buffer_handle_t CommandBuffer,
    const std::vector<ur_exp_command_buffer_sync_point_t> &Dependencies) {
  EventImplPtr NewEvent = nullptr;
  const CGType Type = CommandGroup->getType();
  std::vector<Command *> AuxiliaryCmds;
  std::vector<std::shared_ptr<const void>> AuxiliaryResources;
  AuxiliaryResources = CommandGroup->getAuxiliaryResources();
  CommandGroup->clearAuxiliaryResources();

  {
    WriteLockT Lock = acquireWriteLock();

    Command *NewCmd = nullptr;
    switch (Type) {
    case CGType::UpdateHost:
      NewCmd =
          MGraphBuilder.addCGUpdateHost(std::move(CommandGroup), AuxiliaryCmds);
      break;
    case CGType::CodeplayHostTask:
    case CGType::NativeHostTask: {
      NewCmd = MGraphBuilder.addCG(std::move(CommandGroup), nullptr,
                                   AuxiliaryCmds, EventNeeded);
      break;
    }
    default:
      NewCmd =
          MGraphBuilder.addCG(std::move(CommandGroup), &Queue, AuxiliaryCmds,
                              EventNeeded, CommandBuffer, Dependencies);
    }
    NewEvent = NewCmd->getEvent();
    NewEvent->setSubmissionTime();

    // This is the last moment we can mark the event as discarded.
    // Doing this during command execution would lead to incorrect
    // event handling (as event would change it's state from non-discarded
    // to discarded).
    if (!EventNeeded) {
      NewEvent->setStateDiscarded();
    }
  }

  enqueueCommandForCG(*NewEvent, AuxiliaryCmds);

  if (!AuxiliaryResources.empty())
    registerAuxiliaryResources(NewEvent, std::move(AuxiliaryResources));

  return NewEvent;
}

void Scheduler::enqueueCommandForCG(event_impl &Event,
                                    std::vector<Command *> &AuxiliaryCmds,
                                    BlockingT Blocking) {
  std::vector<Command *> ToCleanUp;
  {
    ReadLockT Lock = acquireReadLock();

    Command *NewCmd = Event.getCommand();

    EnqueueResultT Res;
    bool Enqueued;

    auto CleanUp = [&]() {
      if (NewCmd && (NewCmd->MDeps.size() == 0 && NewCmd->MUsers.size() == 0)) {
        Event.setCommand(nullptr);
        delete NewCmd;
      }
      cleanupCommands(ToCleanUp);
    };

    for (Command *Cmd : AuxiliaryCmds) {
      try {
        Enqueued = GraphProcessor::enqueueCommand(Cmd, Lock, Res, ToCleanUp,
                                                  Cmd, Blocking);

        if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
          throw exception(make_error_code(errc::runtime),
                          "Auxiliary enqueue process failed.");
      } catch (...) {
        // enqueueCommand() func and if statement above may throw an exception,
        // so destroy required resources to avoid memory leak
        CleanUp();
        std::rethrow_exception(std::current_exception());
      }
    }

    if (NewCmd) {
      // TODO: Check if lazy mode.
      EnqueueResultT Res;
      try {
        bool Enqueued = GraphProcessor::enqueueCommand(
            NewCmd, Lock, Res, ToCleanUp, NewCmd, Blocking);
        if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult) {
          throw sycl::detail::set_ur_error(
              sycl::exception(
                  sycl::make_error_code(errc::runtime),
                  std::string("Enqueue process failed.\n") +
                      (NewCmd->getWorkerContext()
                           ? __SYCL_UR_ERROR_REPORT(
                                 NewCmd->getWorkerContext()->getBackend())
                           : " ") +
                      sycl::detail::codeToString(Res.MErrCode)),
              Res.MErrCode);
        }
      } catch (...) {
        // enqueueCommand() func and if statement above may throw an exception,
        // so destroy required resources to avoid memory leak
        CleanUp();
        std::rethrow_exception(std::current_exception());
      }
    }
  }
  cleanupCommands(ToCleanUp);
}

EventImplPtr Scheduler::addCopyBack(Requirement *Req) {
  std::vector<Command *> AuxiliaryCmds;
  Command *NewCmd = nullptr;
  {
    WriteLockT Lock = acquireWriteLock();
    NewCmd = MGraphBuilder.addCopyBack(Req, AuxiliaryCmds);
    // Command was not created because there were no operations with
    // buffer.
    if (!NewCmd)
      return nullptr;
  }

  std::vector<Command *> ToCleanUp;
  // EnqueueCommand will try to enqueue dependencies (previous operations on the
  // buffer). If any dep kernel failed it would be reported as sync exception or
  // async exception on host task completion and enqueue attempt.
  // No need to report those failures again in copy back submission. So report
  // only copy back auxiliary and main command failures.
  bool CopyBackCmdsFailed = false;
  try {
    ReadLockT Lock = acquireReadLock();
    EnqueueResultT Res;
    bool Enqueued = false;

    for (Command *Cmd : AuxiliaryCmds) {
      Enqueued = GraphProcessor::enqueueCommand(Cmd, Lock, Res, ToCleanUp, Cmd);
      if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult) {
        CopyBackCmdsFailed |= Res.MCmd == Cmd;
        throw exception(make_error_code(errc::runtime),
                        "Enqueue process failed.");
      }
    }

    Enqueued =
        GraphProcessor::enqueueCommand(NewCmd, Lock, Res, ToCleanUp, NewCmd);
    if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult) {
      CopyBackCmdsFailed |= Res.MCmd == NewCmd;
      throw exception(make_error_code(errc::runtime),
                      "Enqueue process failed.");
    }
  } catch (...) {
    if (CopyBackCmdsFailed) {
      auto WorkerQueue = NewCmd->getEvent()->getWorkerQueue();
      assert(WorkerQueue &&
             "WorkerQueue for CopyBack command must be not null");
      reportAsyncException(WorkerQueue, std::current_exception());
    }
  }
  EventImplPtr NewEvent = NewCmd->getEvent();
  cleanupCommands(ToCleanUp);
  return NewEvent;
}

Scheduler &Scheduler::getInstance() {
  return GlobalHandler::instance().getScheduler();
}

bool Scheduler::isInstanceAlive() {
  return GlobalHandler::instance().isSchedulerAlive();
}

bool Scheduler::waitForEvent(event_impl &Event, bool *Success) {
  const uint64_t Generation =
      MAuxiliaryResourcesGeneration.load(std::memory_order_relaxed);
  ReadLockT Lock = acquireReadLock();
  // It's fine to leave the lock unlocked upon return from waitForEvent as
  // there's no more actions to do here with graph
  std::vector<Command *> ToCleanUp;
  GraphProcessor::waitForEvent(Event, Lock, ToCleanUp,
                               /*LockTheLock=*/false, Success);
  cleanupCommands(ToCleanUp, /*ScanAuxiliaryResources*/ false);
  return MAuxiliaryResourcesGeneration.load(std::memory_order_relaxed) !=
         Generation;
}

bool Scheduler::isEventHeldInRuntime(event_impl &Event) {
  // Commands are cleaned up only under the write lock, so the read lock keeps
  // the command alive while it is inspected.
  ReadLockT Lock = acquireReadLock();
  Command *Cmd = Event.getCommand();
  return Cmd && !Cmd->isSuccessfullyEnqueuedSync();
}

bool Scheduler::removeMemoryObject(detail::SYCLMemObjI *MemObj,
                                   bool StrictLock) {
  MemObjRecord *Record = MGraphBuilder.getMemObjRecord(MemObj);
  if (!Record)
    // No operations were performed on the mem object
    return true;

#ifdef _WIN32
  // If we are shutting down on Windows it may not be
  // safe to wait on host threads, as the OS may
  // abandon them. But no worries, the memory WILL be reclaimed.
  bool allowWait =
      MemObj->hasUserDataPtr() || GlobalHandler::instance().isOkToDefer();
  if (!allowWait) {
    StrictLock = false;
  }
#else
  bool allowWait = true;
#endif

  if (allowWait) {
    // This only needs a shared mutex as it only involves enqueueing and
    // awaiting for events
    ReadLockT Lock = StrictLock ? ReadLockT(MGraphLock)
                                : ReadLockT(MGraphLock, std::try_to_lock);
    if (!Lock.owns_lock())
      return false;
    waitForRecordToFinish(Record, Lock);
  }
  {
    // If allowWait is false, it means the application is shutting down.
    // On Windows we can't safely wait on threads, because they have likely been
    // abandoned. So we will try to get the lock. If we can, great, we'll remove
    // the record. But if we can't, we just skip. The OS will reclaim the
    // memory.
    WriteLockT Lock = StrictLock ? acquireWriteLock()
                                 : WriteLockT(MGraphLock, std::try_to_lock);
    if (!Lock.owns_lock()) {

      if (allowWait)
        return false; // Record was not removed, the caller may try again.
      else
        return true; // skip.
    }
    MGraphBuilder.decrementLeafCountersForRecord(Record);
    MGraphBuilder.cleanupCommandsForRecord(Record);
    MGraphBuilder.removeRecordForMemObj(MemObj);
  }
  return true;
}

EventImplPtr Scheduler::addHostAccessor(Requirement *Req) {
  std::vector<Command *> AuxiliaryCmds;
  EventImplPtr NewCmdEvent = nullptr;

  {
    WriteLockT Lock = acquireWriteLock();

    Command *NewCmd = MGraphBuilder.addHostAccessor(Req, AuxiliaryCmds);
    if (!NewCmd)
      return nullptr;
    NewCmdEvent = NewCmd->getEvent();
  }

  std::vector<Command *> ToCleanUp;
  {
    ReadLockT Lock = acquireReadLock();
    EnqueueResultT Res;
    bool Enqueued;

    for (Command *Cmd : AuxiliaryCmds) {
      Enqueued = GraphProcessor::enqueueCommand(Cmd, Lock, Res, ToCleanUp, Cmd);
      if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
        throw exception(make_error_code(errc::runtime),
                        "Enqueue process failed.");
    }

    if (Command *NewCmd = NewCmdEvent->getCommand()) {
      Enqueued =
          GraphProcessor::enqueueCommand(NewCmd, Lock, Res, ToCleanUp, NewCmd);
      if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
        throw exception(make_error_code(errc::runtime),
                        "Enqueue process failed.");
    }
  }

  cleanupCommands(ToCleanUp);
  return NewCmdEvent;
}

void Scheduler::releaseHostAccessor(Requirement *Req) {
  Command *const BlockedCmd = Req->MBlockedCmd;

  std::vector<Command *> ToCleanUp;
  {
    ReadLockT Lock = acquireReadLock();

    assert(BlockedCmd && "Can't find appropriate command to unblock");

    {
      std::lock_guard<std::mutex> Guard(BlockedCmd->MBlockedUsersMutex);
      BlockedCmd->MEnqueueStatus = EnqueueResultT::SyclEnqueueReady;
    }
    // Commands whose blocking waiters deferred on BlockedCmd.
    retryEnqueueBlockedUsers(BlockedCmd->MBlockedUsers, Lock, ToCleanUp);

    enqueueLeavesOfReqUnlocked(Req, Lock, ToCleanUp);
  }
  cleanupCommands(ToCleanUp);
}

void Scheduler::enqueueLeavesOfReqUnlocked(const Requirement *const Req,
                                           ReadLockT &GraphReadLock,
                                           std::vector<Command *> &ToCleanUp) {
  MemObjRecord *Record = Req->MSYCLMemObj->MRecord.get();
  auto EnqueueLeaves = [&ToCleanUp, &GraphReadLock](LeavesCollection &Leaves) {
    for (Command *Cmd : Leaves) {
      EnqueueResultT Res;
      bool Enqueued = GraphProcessor::enqueueCommand(Cmd, GraphReadLock, Res,
                                                     ToCleanUp, Cmd);
      if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
        throw exception(make_error_code(errc::runtime),
                        "Enqueue process failed.");
    }
  };

  EnqueueLeaves(Record->MReadLeaves);
  EnqueueLeaves(Record->MWriteLeaves);
}

void Scheduler::retryEnqueueBlockedUsers(events_range ToEnqueue,
                                         ReadLockT &GraphReadLock,
                                         std::vector<Command *> &ToCleanUp) {
  for (event_impl &Event : ToEnqueue) {
    Command *Cmd = Event.getCommand();
    if (!Cmd)
      continue;
    EnqueueResultT Res;
    // BLOCKING re-registers Cmd on any command that still blocks it, so that
    // its waiter is not lost.
    bool Enqueued = GraphProcessor::enqueueCommand(Cmd, GraphReadLock, Res,
                                                   ToCleanUp, Cmd, BLOCKING);
    if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
      throw exception(make_error_code(errc::runtime),
                      "Enqueue process failed.");
  }
}

void Scheduler::releaseResources(BlockingT Blocking) {
  //  There might be some commands scheduled for post enqueue cleanup that
  //  haven't been freed because of the graph mutex being locked at the time,
  //  clean them up now.
  cleanupCommands({});

  cleanupAuxiliaryResources(Blocking);
  // We need loop since sometimes we may need new objects to be added to
  // deferred mem objects storage during cleanup. Known example is: we cleanup
  // existing deferred mem objects under write lock, during this process we
  // cleanup commands related to this record, command may have last reference to
  // queue_impl, ~queue_impl is called and buffer for assert (which is created
  // with size only so all confitions for deferred release are satisfied) is
  // added to deferred mem obj storage. So we may end up with leak.
  do {
    cleanupDeferredMemObjects(Blocking);
  } while (Blocking == BlockingT::BLOCKING && !isDeferredMemObjectsEmpty());
}

void Scheduler::releaseResourcesAfterWait(event_impl &Event,
                                          bool ScanAuxiliaryResources) {
  const uint64_t Generation =
      MAuxiliaryResourcesGeneration.load(std::memory_order_relaxed);
  cleanupCommands({}, /*ScanAuxiliaryResources*/ false);
  cleanupAuxiliaryResourcesForEvent(Event);
  if (ScanAuxiliaryResources || MAuxiliaryResourcesGeneration.load(
                                    std::memory_order_relaxed) != Generation)
    cleanupAuxiliaryResources(BlockingT::NON_BLOCKING);
  cleanupDeferredMemObjects(BlockingT::NON_BLOCKING);
}

MemObjRecord *Scheduler::getMemObjRecord(const Requirement *const Req) {
  return Req->MSYCLMemObj->MRecord.get();
}

void Scheduler::cleanupCommands(const std::vector<Command *> &Cmds,
                                bool ScanAuxiliaryResources) {
  if (ScanAuxiliaryResources)
    cleanupAuxiliaryResources(BlockingT::NON_BLOCKING);
  cleanupDeferredMemObjects(BlockingT::NON_BLOCKING);

  if (Cmds.empty()) {
    std::lock_guard<std::mutex> Lock{MDeferredCleanupMutex};
    if (MDeferredCleanupCommands.empty())
      return;
  }

  WriteLockT Lock(MGraphLock, std::try_to_lock);
  // In order to avoid deadlocks related to blocked commands, defer cleanup if
  // the lock wasn't acquired.
  if (Lock.owns_lock()) {
    for (Command *Cmd : Cmds) {
      MGraphBuilder.cleanupCommand(Cmd);
    }
    std::vector<Command *> DeferredCleanupCommands;
    {
      std::lock_guard<std::mutex> Lock{MDeferredCleanupMutex};
      std::swap(DeferredCleanupCommands, MDeferredCleanupCommands);
      MDeferredResourcesCount.fetch_sub(DeferredCleanupCommands.size(),
                                        std::memory_order_relaxed);
    }
    for (Command *Cmd : DeferredCleanupCommands) {
      MGraphBuilder.cleanupCommand(Cmd);
    }

  } else {
    std::lock_guard<std::mutex> Lock{MDeferredCleanupMutex};
    MDeferredCleanupCommands.insert(MDeferredCleanupCommands.end(),
                                    Cmds.begin(), Cmds.end());
    MDeferredResourcesCount.fetch_add(Cmds.size(), std::memory_order_relaxed);
  }
}

void Scheduler::NotifyHostTaskCompletion(Command *Cmd) {
  // Completing command's event along with unblocking enqueue readiness of
  // empty command may lead to quick deallocation of MThisCmd by some cleanup
  // process. Thus we'll copy deps prior to completing of event and unblocking
  // of empty command.
  // Also, it's possible to have record deallocated prior to enqueue process.
  // Thus we employ read-lock of graph.

  std::vector<Command *> ToCleanUp;
  auto CmdEvent = Cmd->getEvent();
  auto QueueImpl = CmdEvent->getSubmittedQueue();
  assert(QueueImpl && "Submitted queue for host task must not be null");
  {
    ReadLockT Lock = acquireReadLock();

    std::vector<DepDesc> Deps = Cmd->MDeps;
    // Host tasks are cleaned up upon completion rather than enqueuing.
    if (Cmd->MLeafCounter == 0) {
      ToCleanUp.push_back(Cmd);
      Cmd->MMarkedForCleanup = true;
    }
    {
      std::lock_guard<std::mutex> Guard(Cmd->MBlockedUsersMutex);
      // update self-event status
      CmdEvent->setComplete();
    }
    Scheduler::retryEnqueueBlockedUsers(Cmd->MBlockedUsers, Lock, ToCleanUp);
  }
  QueueImpl->revisitUnenqueuedCommandsState(CmdEvent);

  cleanupCommands(ToCleanUp);
}

void Scheduler::deferMemObjRelease(const std::shared_ptr<SYCLMemObjI> &MemObj) {
  {
    std::lock_guard<std::mutex> Lock{MDeferredMemReleaseMutex};
    MDeferredMemObjRelease.push_back(MemObj);
    MDeferredResourcesCount.fetch_add(1, std::memory_order_relaxed);
  }
  cleanupDeferredMemObjects(BlockingT::NON_BLOCKING);
}

inline bool Scheduler::isDeferredMemObjectsEmpty() {
  std::lock_guard<std::mutex> Lock{MDeferredMemReleaseMutex};
  return MDeferredMemObjRelease.empty();
}

void Scheduler::cleanupDeferredMemObjects(BlockingT Blocking) {
  if (isDeferredMemObjectsEmpty())
    return;
  if (Blocking == BlockingT::BLOCKING) {
    std::vector<std::shared_ptr<SYCLMemObjI>> TempStorage;
    {
      std::lock_guard<std::mutex> LockDef{MDeferredMemReleaseMutex};
      MDeferredMemObjRelease.swap(TempStorage);
      MDeferredResourcesCount.fetch_sub(TempStorage.size(),
                                        std::memory_order_relaxed);
    }
    // if any objects in TempStorage exist - it is leaving scope and being
    // deleted
  }

  std::vector<std::shared_ptr<SYCLMemObjI>> ObjsReadyToRelease;
  {
    // Lock is needed for checkLeavesCompletion - if walks through Record leaves
    ReadLockT Lock = ReadLockT(MGraphLock, std::try_to_lock);
    if (Lock.owns_lock()) {
      // Not expected that Blocking == true will be used in parallel with
      // adding MemObj to storage, no such scenario.
      std::lock_guard<std::mutex> LockDef{MDeferredMemReleaseMutex};
      auto MemObjIt = MDeferredMemObjRelease.begin();
      while (MemObjIt != MDeferredMemObjRelease.end()) {
        MemObjRecord *Record = MGraphBuilder.getMemObjRecord((*MemObjIt).get());
        if (!checkLeavesCompletion(Record)) {
          MemObjIt++;
          continue;
        }
        ObjsReadyToRelease.push_back(*MemObjIt);
        MemObjIt = MDeferredMemObjRelease.erase(MemObjIt);
        MDeferredResourcesCount.fetch_sub(1, std::memory_order_relaxed);
      }
    }
  }
  auto ReleaseCandidateIt = ObjsReadyToRelease.begin();
  while (ReleaseCandidateIt != ObjsReadyToRelease.end()) {
    if (!removeMemoryObject(ReleaseCandidateIt->get(), false))
      break;
    ReleaseCandidateIt = ObjsReadyToRelease.erase(ReleaseCandidateIt);
  }
  if (!ObjsReadyToRelease.empty()) {
    std::lock_guard<std::mutex> LockDef{MDeferredMemReleaseMutex};
    MDeferredResourcesCount.fetch_add(ObjsReadyToRelease.size(),
                                      std::memory_order_relaxed);
    MDeferredMemObjRelease.insert(
        MDeferredMemObjRelease.end(),
        std::make_move_iterator(ObjsReadyToRelease.begin()),
        std::make_move_iterator(ObjsReadyToRelease.end()));
  }
}

template <typename MapT>
static void registerAuxiliaryResourcesNoLock(
    MapT &AuxiliaryResources, const EventImplPtr &Event,
    std::vector<std::shared_ptr<const void>> &&Resources) {
  std::vector<std::shared_ptr<const void>> &StoredResources =
      AuxiliaryResources
          .try_emplace(Event.get(), Event,
                       std::vector<std::shared_ptr<const void>>{})
          .first->second.second;
  StoredResources.insert(StoredResources.end(),
                         std::make_move_iterator(Resources.begin()),
                         std::make_move_iterator(Resources.end()));
}

void Scheduler::takeAuxiliaryResources(const EventImplPtr &Dst,
                                       const EventImplPtr &Src) {
  std::unique_lock<std::mutex> Lock{MAuxiliaryResourcesMutex};
  auto Iter = MAuxiliaryResources.find(Src.get());
  if (Iter == MAuxiliaryResources.end()) {
    return;
  }
  // Moving onto an existing Dst entry removes one entry in total.
  bool DstIsNewEntry =
      MAuxiliaryResources.find(Dst.get()) == MAuxiliaryResources.end();
  registerAuxiliaryResourcesNoLock(MAuxiliaryResources, Dst,
                                   std::move(Iter->second.second));
  MAuxiliaryResources.erase(Iter);
  MAuxiliaryResourcesGeneration.fetch_add(1, std::memory_order_relaxed);
  if (!DstIsNewEntry)
    MDeferredResourcesCount.fetch_sub(1, std::memory_order_relaxed);
}

void Scheduler::registerAuxiliaryResources(
    EventImplPtr &Event, std::vector<std::shared_ptr<const void>> Resources) {
  std::unique_lock<std::mutex> Lock{MAuxiliaryResourcesMutex};
  bool IsNewEntry =
      MAuxiliaryResources.find(Event.get()) == MAuxiliaryResources.end();
  registerAuxiliaryResourcesNoLock(MAuxiliaryResources, Event,
                                   std::move(Resources));
  MAuxiliaryResourcesGeneration.fetch_add(1, std::memory_order_relaxed);
  if (IsNewEntry)
    MDeferredResourcesCount.fetch_add(1, std::memory_order_relaxed);
}

void Scheduler::cleanupAuxiliaryResourcesForEvent(event_impl &Event) {
  AuxiliaryResourceMap::node_type Released;
  {
    std::lock_guard<std::mutex> Lock{MAuxiliaryResourcesMutex};
    auto It = MAuxiliaryResources.find(&Event);
    if (It != MAuxiliaryResources.end() && Event.isCompleted()) {
      Released = MAuxiliaryResources.extract(It);
      MDeferredResourcesCount.fetch_sub(1, std::memory_order_relaxed);
    }
  }
}

void Scheduler::cleanupAuxiliaryResources(BlockingT Blocking) {
  if (Blocking == BlockingT::NON_BLOCKING) {
    std::vector<decltype(MAuxiliaryResources)::node_type> Released;
    {
      std::lock_guard<std::mutex> Lock{MAuxiliaryResourcesMutex};
      for (auto It = MAuxiliaryResources.begin();
           It != MAuxiliaryResources.end();) {
        if (It->second.first->isCompleted()) {
          Released.push_back(MAuxiliaryResources.extract(It++));
          MDeferredResourcesCount.fetch_sub(1, std::memory_order_relaxed);
        } else {
          ++It;
        }
      }
    }
    return;
  }

  while (true) {
    EventImplPtr Event;
    std::vector<std::shared_ptr<const void>> Resources;
    {
      std::lock_guard<std::mutex> Lock{MAuxiliaryResourcesMutex};
      if (MAuxiliaryResources.empty())
        return;

      auto It = MAuxiliaryResources.begin();
      Event = It->second.first;
      Resources = std::move(It->second.second);
      MAuxiliaryResources.erase(It);
      MDeferredResourcesCount.fetch_sub(1, std::memory_order_relaxed);
    }

    try {
      Event->waitInternal();
    } catch (...) {
      std::lock_guard<std::mutex> Lock{MAuxiliaryResourcesMutex};
      const bool IsNewEntry =
          MAuxiliaryResources.find(Event.get()) == MAuxiliaryResources.end();
      registerAuxiliaryResourcesNoLock(MAuxiliaryResources, Event,
                                       std::move(Resources));
      MAuxiliaryResourcesGeneration.fetch_add(1, std::memory_order_relaxed);
      if (IsNewEntry)
        MDeferredResourcesCount.fetch_add(1, std::memory_order_relaxed);
      throw;
    }
    Resources.clear();
    Event.reset();
  }
}

ur_kernel_handle_t Scheduler::completeSpecConstMaterialization(
    [[maybe_unused]] queue_impl &Queue,
    [[maybe_unused]] const RTDeviceBinaryImage *BinImage,
    [[maybe_unused]] std::string_view KernelName,
    [[maybe_unused]] std::vector<unsigned char> &SpecConstBlob) {
#if SYCL_EXT_JIT_ENABLE
  return detail::jit_compiler::get_instance().materializeSpecConstants(
      Queue, BinImage, KernelName, SpecConstBlob);
#else  // SYCL_EXT_JIT_ENABLE
  if (detail::SYCLConfig<detail::SYCL_RT_WARNING_LEVEL>::get() > 0) {
    std::cerr << "WARNING: Materialization of spec constants not supported by "
                 "this build\n";
  }
  return nullptr;
#endif // SYCL_EXT_JIT_ENABLE
}

EventImplPtr Scheduler::addCommandGraphUpdate(
    ext::oneapi::experimental::detail::exec_graph_impl *Graph,
    ext::oneapi::experimental::detail::nodes_range Nodes, queue_impl *Queue,
    std::vector<Requirement *> Requirements,
    std::vector<detail::EventImplPtr> &Events) {
  std::vector<Command *> AuxiliaryCmds;
  EventImplPtr NewCmdEvent = nullptr;

  {
    WriteLockT Lock = acquireWriteLock();

    Command *NewCmd = MGraphBuilder.addCommandGraphUpdate(
        Graph, std::move(Nodes), Queue, std::move(Requirements), Events,
        AuxiliaryCmds);
    if (!NewCmd)
      return nullptr;
    NewCmdEvent = NewCmd->getEvent();
  }

  std::vector<Command *> ToCleanUp;
  {
    ReadLockT Lock = acquireReadLock();
    EnqueueResultT Res;
    bool Enqueued;

    for (Command *Cmd : AuxiliaryCmds) {
      Enqueued = GraphProcessor::enqueueCommand(Cmd, Lock, Res, ToCleanUp, Cmd);
      if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
        throw exception(make_error_code(errc::runtime),
                        "Enqueue process failed.");
    }

    if (Command *NewCmd = NewCmdEvent->getCommand()) {
      Enqueued =
          GraphProcessor::enqueueCommand(NewCmd, Lock, Res, ToCleanUp, NewCmd);
      if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
        throw exception(make_error_code(errc::runtime),
                        "Enqueue process failed.");
    }
  }

  cleanupCommands(ToCleanUp);
  return NewCmdEvent;
}

// Whether the command \p Event was created for can be left to the backend.
static bool isOwnCommandSafeForSchedulerBypass(event_impl &Event,
                                               context_impl &Context) {
  // Events that don't have an initialized context are throwaway events that
  // don't represent actual dependencies. Calling getContextImpl() would set
  // their context, which we wish to avoid as it is expensive.
  // NOP events also don't represent actual dependencies.
  if (Event.isDefaultConstructed() || Event.isNOP())
    return true;

  if (Event.isHost())
    return Event.isCompleted();

  // Cross-context dependencies can't be passed to the backend directly.
  if (&Event.getContextImpl() != &Context)
    return false;

  // A nullptr here means that the commmand does not produce a UR event or it
  // hasn't been enqueued yet.
  return Event.getHandle() != nullptr;
}

static bool isEventSafeForSchedulerBypass(event_impl &Event,
                                          context_impl &Context) {
  if (!isOwnCommandSafeForSchedulerBypass(Event, Context))
    return false;

  // The event may stand for more work than its own command (the event of an
  // executable graph execution has the events of the graph's other final
  // partitions attached). Whatever the event itself is - a backend event, a
  // completed host task, a NOP - the attached events have to be safe on their
  // own.
  for (const EventImplPtr &Attached : Event.getPostCompleteEvents())
    if (!isEventSafeForSchedulerBypass(*Attached, Context))
      return false;
  return true;
}

bool Scheduler::areEventsSafeForSchedulerBypass(events_range DepEvents,
                                                context_impl &Context) {
  return all_of(DepEvents, [&Context](sycl::detail::event_impl &Event) {
    return isEventSafeForSchedulerBypass(Event, Context);
  });
}

void Scheduler::reportAsyncException(
    const std::shared_ptr<queue_impl> &QueuePtr,
    const std::exception_ptr &ExceptionPtr) {
  std::lock_guard<std::mutex> Lock(MAsyncExceptionsMutex);
  MAsyncExceptions[AsyncExceptionKey{QueuePtr,
                                     QueuePtr->getContextImplWeakPtr()}]
      .PushBack(ExceptionPtr);
}

void Scheduler::flushAsyncExceptions() {
  decltype(MAsyncExceptions) AsyncExceptions;
  {
    std::lock_guard<std::mutex> Lock(MAsyncExceptionsMutex);
    std::swap(AsyncExceptions, MAsyncExceptions);
  }
  for (auto &ExceptionsEntryIt : AsyncExceptions) {
    exception_list Exceptions = std::move(ExceptionsEntryIt.second);

    if (Exceptions.size() == 0)
      continue;

    std::shared_ptr<queue_impl> Queue = ExceptionsEntryIt.first.first.lock();
    if (Queue && Queue->getAsynchHandler()) {
      Queue->getAsynchHandler()(std::move(Exceptions));
      continue;
    }

    std::shared_ptr<context_impl> Context =
        ExceptionsEntryIt.first.second.lock();
    if (Context && Context->get_async_handler()) {
      Context->get_async_handler()(std::move(Exceptions));
    } else {
      // If the queue is dead, use the default handler.
      defaultAsyncHandler(std::move(Exceptions));
    }
  }
}

} // namespace detail
} // namespace _V1
} // namespace sycl
