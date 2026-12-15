// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// SYCL runtime may construct global objects at function scope. The test ensures
// such objects do not cause problems if the first call to SYCL is inside main
// and the last call is in global destructor.
//
// The global object is constructed before the SYCL runtime and the backends
// are initialized, so it is destroyed after they have started to shut down.
// The backends may have destroyed their own static state by then, so the
// runtime cannot run a command at that point. It must refuse the command with
// an exception that has the errc::runtime error code, and must not crash or
// hang.

#include <sycl/detail/core.hpp>

#include <cstdlib>
#include <iostream>

class ComplexClass {
public:
  ComplexClass(bool IsGlobal) : IsGlobal(IsGlobal) {}

  ~ComplexClass() {
    bool Refused = false;
    try {
      sycl::device Device;
      sycl::queue Queue{Device};
      sycl::buffer<int, 1> Buf{sycl::range<1>{16}};
      Queue.submit([&](sycl::handler &CGH) {
        auto Acc = Buf.get_access<sycl::access_mode::read_write>(CGH);
        CGH.single_task<class Dummy>([=]() { Acc[0] = 42; });
      });
    } catch (const sycl::exception &E) {
      if (E.code() != sycl::errc::runtime) {
        std::cerr << "Unexpected error code: " << E.what() << std::endl;
        std::_Exit(1);
      }
      Refused = true;
    }

    // The object local to main is destroyed while the runtime is fully alive.
    if (!IsGlobal && Refused) {
      std::cerr << "Command was refused before main exited" << std::endl;
      std::_Exit(1);
    }

#ifdef __linux__
    // On Linux the runtime starts to shut down before the global object is
    // destroyed. On Windows the global objects of the executable are destroyed
    // before the SYCL library is notified, so the command may still run there.
    if (IsGlobal && !Refused) {
      std::cerr << "Command was not refused during program exit" << std::endl;
      std::_Exit(1);
    }
#endif
  }

private:
  bool IsGlobal;
};

ComplexClass Obj{/*IsGlobal*/ true};

int main() {
  ComplexClass Obj2{/*IsGlobal*/ false};

  return 0;
}
