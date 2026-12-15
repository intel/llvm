/// Tests the behaviors of using -fsycl with the old Intel GPU names, e.g. pvc.
/// -fsycl-targets=intel_gpu_<name> compiles them for spir64_gen, and
/// --offload-arch rejects them in favor of the Intel GPU names, e.g. xe-pvc.

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

/// --offload-arch takes Intel GPU names such as xe-pvc, not the old Intel GPU
/// names such as pvc. The error suggests the Intel GPU name if there is one,
/// otherwise -fsycl-targets.
// RUN: not %clangxx -### -fsycl --offload-arch=pvc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=pvc -DUSE=--offload-arch=xe-pvc
// RUN: not %clangxx -### -fsycl --offload-arch=bmg_g21 %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=bmg_g21 -DUSE=--offload-arch=xe-bmg-g21
// RUN: not %clangxx -### -fsycl --offload-arch=pvc_vg %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=pvc_vg -DUSE=--offload-arch=xe-pvc-vg
// RUN: not %clangxx -### -fsycl --offload-arch=dg2_g10 %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=dg2_g10 -DUSE=--offload-arch=xe-dg2-g10
// RUN: not %clangxx -### -fsycl --offload-arch=skl %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=skl -DUSE=-fsycl-targets=intel_gpu_skl
// RUN: not %clangxx -### -fsycl --offload-arch=icllp %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=icllp -DUSE=-fsycl-targets=intel_gpu_icllp
// RUN: not %clangxx -### -fsycl --offload-arch=mtl_s %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=mtl_s -DUSE=-fsycl-targets=intel_gpu_mtl_s
// RUN: not %clangxx -### -fsycl --offload-targets=spirv64-unknown-unknown \
// RUN:   --offload-arch=pvc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OLD-NAME -DNAME=pvc -DUSE=--offload-arch=xe-pvc
// OLD-NAME: error: '[[NAME]]' is not supported with '--offload-arch'; use '[[USE]]' instead

/// Intel CPU names are not affected.
// RUN: %clangxx -### -fsycl --offload-arch=corei7 --no-offloadlib %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CPU-NAME --implicit-check-not=error:
// CPU-NAME: "-triple" "spir64_x86_64-unknown-unknown"

// SYCL AOT compilation to Intel GPUs using -fsycl-targets=intel_gpu_<name>.

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_bdw %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=bdw -DMAC_STR=BDW

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_skl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=skl -DMAC_STR=SKL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_kbl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=kbl -DMAC_STR=KBL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_cfl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=cfl -DMAC_STR=CFL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_apl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=apl -DMAC_STR=APL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_bxt %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=apl -DMAC_STR=APL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_glk %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=glk -DMAC_STR=GLK

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_whl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=whl -DMAC_STR=WHL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_aml %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=aml -DMAC_STR=AML

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_cml %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=cml -DMAC_STR=CML

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_icllp %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=icllp -DMAC_STR=ICLLP

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_icl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=icllp -DMAC_STR=ICLLP

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_ehl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=ehl -DMAC_STR=EHL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_jsl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=ehl -DMAC_STR=EHL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_tgllp %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=tgllp -DMAC_STR=TGLLP

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_tgl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=tgllp -DMAC_STR=TGLLP

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_rkl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=rkl -DMAC_STR=RKL

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_adl_s %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=adl_s -DMAC_STR=ADL_S

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_rpl_s %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=adl_s -DMAC_STR=ADL_S

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_adl_p %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=adl_p -DMAC_STR=ADL_P

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_adl_n %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=adl_n -DMAC_STR=ADL_N

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_dg1 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=dg1 -DMAC_STR=DG1

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_acm_g10 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=acm_g10 -DMAC_STR=ACM_G10

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_dg2_g10 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=acm_g10 -DMAC_STR=ACM_G10

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_acm_g11 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=acm_g11 -DMAC_STR=ACM_G11

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_dg2_g11 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=acm_g11 -DMAC_STR=ACM_G11

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_acm_g12 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=acm_g12 -DMAC_STR=ACM_G12

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_dg2_g12 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU -DDEV_STR=acm_g12 -DMAC_STR=ACM_G12

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_pvc %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=pvc -DMAC_STR=PVC

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_pvc_vg %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=pvc_vg -DMAC_STR=PVC_VG

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_mtl_u %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=mtl_u -DMAC_STR=MTL_U

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_mtl_s %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=mtl_u -DMAC_STR=MTL_U

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_arl_u %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=mtl_u -DMAC_STR=MTL_U

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_arl_s %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=mtl_u -DMAC_STR=MTL_U

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_mtl_h %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=mtl_h -DMAC_STR=MTL_H

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_arl_h %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=arl_h -DMAC_STR=ARL_H

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_bmg_g21 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=bmg_g21 -DMAC_STR=BMG_G21

// RUN: %clangxx -### -ccc-install-dir %{clang_install_dir} --offload-new-driver -fsycl -fsycl-targets=intel_gpu_lnl_m %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=lnl_m -DMAC_STR=LNL_M

// SYCL AOT compilation to Intel GPUs using -fsycl-targets=intel_gpu_*. The
// resolved device must be bound as the offload arch, including devices that
// have no OffloadArch entry, rather than falling back to arch=generic.

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_bmg_g31 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=bmg_g31 -DMAC_STR=BMG_G31

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_20_2_0 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=bmg_g31 -DMAC_STR=BMG_G31

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_ptl_h %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=ptl_h -DMAC_STR=PTL_H

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_30_0_4 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=ptl_h -DMAC_STR=PTL_H

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_ptl_u %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=ptl_u -DMAC_STR=PTL_U

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_30_1_1 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=ptl_u -DMAC_STR=PTL_U

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_wcl %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=wcl -DMAC_STR=WCL

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_30_3_0 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=wcl -DMAC_STR=WCL

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_nvl_s %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=nvl_s -DMAC_STR=NVL_S

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_30_4_0 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=nvl_s -DMAC_STR=NVL_S

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_nvl_u %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=nvl_u -DMAC_STR=NVL_U

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_30_5_0 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=nvl_u -DMAC_STR=NVL_U

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_nvl_p %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=nvl_p -DMAC_STR=NVL_P

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_35_10_0 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=nvl_p -DMAC_STR=NVL_P

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_cri %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=cri -DMAC_STR=CRI

// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_35_11_0 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefixes=TARGET-TRIPLE-GPU,CLANG-OFFLOAD-PACKAGER-GPU-OPTS -DDEV_STR=cri -DMAC_STR=CRI

// Mixed -fsycl-targets: every Intel GPU device must get its own image, even
// when one of them has no OffloadArch entry (bmg_g31). Previously such a device
// was silently dropped when combined with another target.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_pvc,intel_gpu_bmg_g31 %s 2>&1 | \
// RUN:   FileCheck %s --check-prefix=MIXED-GPU
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl -fsycl-targets=intel_gpu_bmg_g31,intel_gpu_pvc %s 2>&1 | \
// RUN:   FileCheck %s --check-prefix=MIXED-GPU
// MIXED-GPU: llvm-offload-binary
// MIXED-GPU-DAG: "--image={{[^"]*}}triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl
// MIXED-GPU-DAG: "--image={{[^"]*}}triple=spir64_gen-unknown-unknown,arch=bmg_g31,kind=sycl

// TARGET-TRIPLE-GPU: clang{{.*}} "-triple" "spir64_gen-unknown-unknown"
// TARGET-TRIPLE-GPU: "-D__SYCL_TARGET_INTEL_GPU_[[MAC_STR]]__"
// CLANG-OFFLOAD-PACKAGER-GPU: llvm-offload-binary{{.*}} "--image={{.*}}triple=spir64_gen-unknown-unknown,arch=[[DEV_STR]],kind=sycl"
// CLANG-OFFLOAD-PACKAGER-GPU-OPTS: llvm-offload-binary{{.*}} "--image={{.*}}triple=spir64_gen-unknown-unknown,arch=[[DEV_STR]],kind=sycl{{.*}}"
