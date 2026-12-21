add_sycl_unittest(QueueTests OBJECT
  DeviceCheck.cpp
  Hash.cpp
  USM.cpp
  Wait.cpp
  GetProfilingInfo.cpp
  ShortcutFunctions.cpp
  InOrderQueue.cpp
  InteropRetain.cpp
  Priority.cpp
  KhrProperties.cpp
  KhrUSMProperties.cpp
  Properties.cpp
  Barrier.cpp
  NonUniformWorkGroups.cpp
)
