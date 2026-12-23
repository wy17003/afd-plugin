ARG BASE
FROM ${BASE}
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
WORKDIR /opt/afd-plugin
ARG REV
LABEL org.opencontainers.image.revision=$REV
ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+g${REV}
COPY . ./
RUN source /opt/afd-plugin/tests/npu/recovery_a3/cann.sh && \
    python -m pip install --no-cache-dir "setuptools-scm>=8" "pybind11>=2.12" wheel "pytest>=7" "httpx>=0.27" && \
    AFD_BUILD_ASCEND_OPS=1 SOC_VERSION=910c MAX_JOBS=8 python setup.py build_ext --inplace && \
    AFD_BUILD_ASCEND_OPS=0 python -m pip install --no-build-isolation --no-deps -e . && \
    test -s afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libcust_opapi.so && \
    sha256sum afd_plugin/_C_ascend*.so afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libcust_opapi.so && \
    echo "ed914003a0ebf3987a4f74ecf340d5419be795da6371b24cf32b0daca4234502  csrc/npu/build/ascend_kernels_ascend910_93_proj/op_kernel/afd_mega_moe_activation.h" | sha256sum -c -
ENTRYPOINT ["/bin/bash", "/opt/afd-plugin/tests/npu/recovery_a3/inside.sh"]
