# Pull base image
FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11

ARG SOC_VERSION="ascend910b1"

# pypi.org is unusably slow from this build host (~16 kB/s); Tsinghua is the main
# index and Huawei's mirror is kept as a fallback for Ascend-only wheels.
ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST="pypi.tuna.tsinghua.edu.cn mirrors.huaweicloud.com triton-ascend.osinfra.cn" \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Prepare required system dependencies
RUN apt-get update -y && \
    apt-get install -y --no-install-recommends gcc g++ cmake libnuma-dev wget git curl jq vim build-essential && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* && \
    pip install --upgrade pip packaging setuptools==80.10.2 && \
    pip cache purge

# Repositories are cloned on the build host and copied in: docker build's RUN steps
# time out against github (130s) on this machine, while the identical request from
# the host or from `docker run --network=host` completes in one second.
COPY vllm /workspace/vllm
COPY vllm-ascend /workspace/vllm-ascend
COPY MindSpeed /workspace/MindSpeed
COPY Megatron-LM /workspace/Megatron-LM
COPY verl /workspace/verl
WORKDIR /workspace

# Install repositories with low update frequency
RUN export PIP_EXTRA_INDEX_URL=https://triton-ascend.osinfra.cn/pypi/simple/ && \
    export PIP_TRUSTED_HOST=triton-ascend.osinfra.cn && \
    ARCH=$(uname -m) && \
    # Export and source env
    if [ "$ARCH" = "aarch64" ]; then \
        export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/devlib/linux/aarch64:$LD_LIBRARY_PATH; \
    elif [ "$ARCH" = "x86_64" ]; then \
        export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/x86_64-linux/devlib/linux/x86_64/:$LD_LIBRARY_PATH; \
    fi && \
    source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh && \
    # Install transformers
    pip install transformers==4.57.6 && \
    # Install vllm
    cd /workspace/vllm && pip install -r requirements/build.txt && \
    VLLM_TARGET_DEVICE=empty pip install -v -e. && cd .. && \
    if [ "$ARCH" = "x86_64" ]; then \
        pip install torch==2.9.0+cpu --index-url https://download.pytorch.org/whl/cpu/; \
    fi && \
    # Install vllm-ascend
    cd /workspace/vllm-ascend && pip install -r requirements.txt && \
    export COMPILE_CUSTOM_KERNELS=1 && pip install --no-build-isolation --no-deps -v -e . && cd .. && \
    # Install MindSpeed & Megatron
    pip install -e /workspace/MindSpeed && \
    pip install -e /workspace/Megatron-LM && \
    # Remove existing triton installed by some third-party packages
    pip uninstall -y triton && \
    # Install mbridge
    pip install mbridge && \
    # Clear extra files
    rm -rf /tmp/* /var/tmp/* && \
    pip cache purge


# Prepare and install verl (update frequently)
# Placed after the heavy install layer so adding it does not invalidate that cache.
# requirements-npu.txt pulls TransferQueue straight from github, which times out
# during build; this copy was cloned from gitcode on the host.
COPY TransferQueue /workspace/TransferQueue

RUN export PIP_EXTRA_INDEX_URL=https://triton-ascend.osinfra.cn/pypi/simple/ && \
    cd /workspace/verl && \
    # Install TransferQueue from the local copy, not its github URL.
    grep -v "TransferQueue" requirements-npu.txt > /tmp/req-npu.txt && \
    pip install -r /tmp/req-npu.txt && \
    pip install /workspace/TransferQueue && \
    pip install -v -e . && \
    # mindspeed, triton-ascend and vllm-ascend all require numpy<2, but something in
    # the dependency tree pulls 2.2.6; pin it back explicitly as the last word.
    pip install "numpy==1.26.4" && \
    # Clear extra files
    rm -rf /tmp/* /var/tmp/* && \
    pip cache purge

# Show install results
RUN pip list

# Setting Default Commands
CMD ["/bin/bash"]
