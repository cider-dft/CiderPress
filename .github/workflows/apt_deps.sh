#!/usr/bin/env bash

set -euo pipefail

if [ "$RUNNER_OS" == "Linux" ]
then
    sudo apt-get -qq update
    sudo apt-get -qq install \
	gdb \
        gcc \
	libblas-dev \
	liblapack-dev \
	cmake \
	curl
elif [ "$RUNNER_OS" == "macOS" ]
then
    brew install \
        gdb \
        gcc@14 \
        libomp \
        openblas \
        lapack \
        cmake \
        curl \
        libxc \
        fftw \
        wget
else
    echo "$RUNNER_OS not supported"
    exit 1
fi
