#!/usr/bin/env bash

# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# get_system_info.sh - Script for 'debug' printing all the system info.

ur_build_dir="$(dirname "$(readlink -f "$0")")/../../build"

function check_L0_version {
    if command -v dpkg &> /dev/null; then
        dpkg -l | grep level-zero || \
        dpkg -l | grep libze && \
        return
    fi

    if command -v rpm &> /dev/null; then
        rpm -qa | grep level-zero || \
        rpm -qa | grep libze && \
        return
    fi

    if command -v zypper &> /dev/null; then
        zypper se level-zero || \
        zypper se libze && \
        return
    fi

    echo "libze / level-zero not installed"
}

function system_info {
	echo "**********system_info**********"
	cat /etc/os-release | grep -oP "PRETTY_NAME=\K.*"
	cat /proc/version
	echo "**********SYCL-LS**********"
	# first find libsycl.so and set LD_LIBRARY_PATH, then run sycl-ls
	sycl_found_dirs=$(find -name "libsycl.so" -exec sh -c 'echo $(dirname ${1})' _ {} \;)
	for dir in $sycl_found_dirs; do
		export LD_LIBRARY_PATH="$dir:$LD_LIBRARY_PATH"
	done
	timeout -s SIGKILL 30s find -name sycl-ls -executable -type f -print -exec sh -c '"$1"' _ {} \; 2>/dev/null || echo "sycl-ls not found"
	echo "**********VGA**********"
	lspci | grep -iE 'vga|display'
	echo "**********CUDA Version**********"
	if command -v nvidia-smi &> /dev/null; then
		nvidia-smi
	else
		echo "CUDA not installed"
	fi
	echo "**********NVCC Version**********"
	if command -v nvcc &> /dev/null; then
		nvcc --version
	else
		echo "NVCC not installed"
	fi
	echo "**********L0 Version**********"
	check_L0_version
	echo "**********ROCm Version**********"
	if command -v rocminfo &> /dev/null; then
		rocminfo
	else
		echo "ROCm not installed"
	fi
	echo "**********urinfo**********"
	LD_LIBRARY_PATH=$ur_build_dir/lib $ur_build_dir/bin/urinfo --no-linear-ids --verbose || true
	echo "******OpenCL*******"
	# The driver version of OpenCL Graphics is the compute-runtime version
	clinfo || echo "OpenCL not installed"
	echo "**********list-environment**********"
	echo "PATH=$PATH"
	echo
	echo "CPATH=$CPATH"
	echo
	echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
	echo
	echo "LIBRARY_PATH=$LIBRARY_PATH"
	echo
	echo "PKG_CONFIG_PATH=$PKG_CONFIG_PATH"
	echo
	echo "******list-build-system-versions*******"
	gcc --version 2>/dev/null || true
	echo
	clang --version 2>/dev/null || true
	echo
	make --version 2>/dev/null || true
	echo "**********/proc/modules**********"
	cat /proc/modules
	echo "**********/proc/cmdline**********"
	cat /proc/cmdline
	echo "**********CPU info**********"
	lscpu
	echo "**********/proc/meminfo**********"
	cat /proc/meminfo
	echo "***************installed-packages***************"
	# Instructions below will return some minor errors, as they are dependent on the Linux distribution.
	zypper se --installed-only 2>/dev/null || true
	apt list --installed 2>/dev/null || true
	yum list installed 2>/dev/null || true
}

# Call the function above to print system info.
system_info
