// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cstdint>

namespace tt::runners::blaze {

// The TTS scheduler can hand a freed slot to the next task and ack that
// ALLOCATE before the EVICT ack of the task that left the slot arrives. Slot
// state here is keyed by slot id, so a late EVICT ack must not clear it once
// the slot has moved on: it clears the slot only while the slot still waits
// for an EVICT ack for the same task.
inline bool evictAckClearsSlot(bool slotAwaitsEvictAck, uint32_t slotTaskId,
                               uint32_t ackTaskId) {
  return slotAwaitsEvictAck && slotTaskId == ackTaskId;
}

// The same rule for a slot-to-request map: the ack clears the entry only if
// it is for the request that holds the slot now.
inline bool evictAckClearsRequest(uint32_t slotRequestId,
                                  uint32_t ackRequestId) {
  return slotRequestId == ackRequestId;
}

// A STOP ack finishes the task only while the slot still waits for it for
// that task. A second ack for the same STOP (an older scheduler can send two)
// would otherwise send a second finish and a second EVICT, and that EVICT
// can free the slot of the next task.
inline bool stopAckFinishesTask(bool slotAwaitsStopAck, uint32_t slotTaskId,
                                uint32_t ackTaskId) {
  return slotAwaitsStopAck && slotTaskId == ackTaskId;
}

}  // namespace tt::runners::blaze
