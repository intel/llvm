//===-- graph_processor.cpp - SYCL Graph Processor --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <detail/event_impl.hpp>
#include <detail/queue_impl.hpp>
#include <detail/scheduler/scheduler.hpp>

#include <memory>
#include <vector>

namespace sycl {
inline namespace _V1 {
namespace detail {

void Scheduler::GraphProcessor::waitForEvent(event_impl &Event,
                                             ReadLockT &GraphReadLock,
                                             std::vector<Command *> &ToCleanUp,
                                             bool LockTheLock, bool *Success) {
  Command *Cmd = Event.getCommand();
  // Command can be nullptr if user creates sycl::event explicitly or the
  // event has been waited on by another thread. The events attached to it can
  // still be running though, and nobody else waits for them on behalf of this
  // caller.
  if (!Cmd) {
    GraphReadLock.unlock();
    Event.waitForPostCompleteEvents();
    if (LockTheLock)
      GraphReadLock.lock();
    return;
  }

  EnqueueResultT Res;
  bool Enqueued =
      enqueueCommand(Cmd, GraphReadLock, Res, ToCleanUp, Cmd, BLOCKING);
  if (!Enqueued && EnqueueResultT::SyclEnqueueFailed == Res.MResult)
    // TODO: Reschedule commands.
    throw exception(make_error_code(errc::runtime), "Enqueue process failed.");

  assert(Cmd->getEvent().get() == &Event);

  GraphReadLock.unlock();
  Event.waitInternal(Success);

  if (LockTheLock)
    GraphReadLock.lock();
}

bool Scheduler::GraphProcessor::handleBlockingCmd(
    Command *Cmd, EnqueueResultT &EnqueueResult, Command *RootCommand,
    [[maybe_unused]] BlockingT Blocking) {
  // A caller enqueueing itself does not block on itself.
  if (Cmd == RootCommand)
    return true;
  {
    std::lock_guard<std::mutex> Guard(Cmd->MBlockedUsersMutex);
    if (Cmd->isBlocking()) {
      // Defer even Blocking=true callers; waitForEvent unlocks the graph and
      // parks on the root's event, avoiding the CMPLRLLVM-77682 deadlock.
      const EventImplPtr &RootCmdEvent = RootCommand->getEvent();
      Cmd->addBlockedUserUnique(RootCmdEvent);
      EnqueueResult = EnqueueResultT(EnqueueResultT::SyclEnqueueBlocked, Cmd);

      // Blocked command will be enqueued asynchronously from submission so we
      // need to keep current root code location to report failure properly.
      RootCommand->copySubmissionCodeLocation();
      return false;
    }
  }
  return true;
}

bool Scheduler::GraphProcessor::enqueueCommand(
    Command *Cmd, ReadLockT &GraphReadLock, EnqueueResultT &EnqueueResult,
    std::vector<Command *> &ToCleanUp, Command *RootCommand,
    BlockingT Blocking) {
  if (!Cmd)
    return true;
  if (Cmd->isSuccessfullyEnqueued())
    return handleBlockingCmd(Cmd, EnqueueResult, RootCommand, Blocking);

  // Exit early if the command is blocked (e.g. by a live host accessor).
  // Blocking callers must not wait here: they hold the graph read lock, and
  // the thread that unblocks the command may need the graph lock to do so.
  // Instead, register the root as a blocked user; it is enqueued when the
  // command is unblocked, and waitForEvent waits for it with the lock dropped.
  if (Cmd->isEnqueueBlocked()) {
    if (Blocking) {
      std::lock_guard<std::mutex> Guard(Cmd->MBlockedUsersMutex);
      // Re-check under the mutex the unblocking thread also takes, so that
      // the root is either seen as a blocked user or enqueued normally.
      if (Cmd->isEnqueueBlocked()) {
        Cmd->addBlockedUserUnique(RootCommand->getEvent());
        RootCommand->copySubmissionCodeLocation();
        EnqueueResult = EnqueueResultT(EnqueueResultT::SyclEnqueueBlocked, Cmd);
        return false;
      }
    } else {
      EnqueueResult = EnqueueResultT(EnqueueResultT::SyclEnqueueBlocked, Cmd);
      return false;
    }
  }

  // Recursively enqueue all the implicit + explicit backend level dependencies
  // first and exit immediately if any of the commands cannot be enqueued.
  for (const EventImplPtr &Event : Cmd->getPreparedDepsEvents()) {
    if (Command *DepCmd = Event->getCommand())
      if (!enqueueCommand(DepCmd, GraphReadLock, EnqueueResult, ToCleanUp,
                          RootCommand, Blocking))
        return false;
  }

  // Recursively enqueue all the implicit + explicit host dependencies and
  // exit immediately if any of the commands cannot be enqueued.
  for (const EventImplPtr &Event : Cmd->getPreparedHostDepsEvents()) {
    if (Command *DepCmd = Event->getCommand())
      if (!enqueueCommand(DepCmd, GraphReadLock, EnqueueResult, ToCleanUp,
                          RootCommand, Blocking))
        return false;
  }

  // Only graph read lock is to be held here.
  // Enqueue process of a command may last quite a time. Having graph locked can
  // introduce some thread starving (i.e. when the other thread attempts to
  // acquire write lock and add a command to graph). Releasing read lock without
  // other safety measures isn't an option here as the other thread could go
  // into graph cleanup process (due to some event complete) and remove some
  // dependencies from dependencies of the user of this command.
  // An example: command A depends on commands B and C. This thread wants to
  // enqueue A. Hence, it needs to enqueue B and C. So this thread gets into
  // dependency list and starts enqueueing B right away. The other thread waits
  // on completion of C and starts cleanup process. This thread is still in the
  // middle of enqueue of B. The other thread modifies dependency list of A by
  // removing C out of it. Iterators become invalid.
  bool Result = Cmd->enqueue(EnqueueResult, ToCleanUp);
  if (Result)
    Result = handleBlockingCmd(Cmd, EnqueueResult, RootCommand, Blocking);
  return Result;
}

} // namespace detail
} // namespace _V1
} // namespace sycl
