ARG BASE
FROM ${BASE}
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
WORKDIR /opt/afd-full-a3
ARG REV
LABEL org.opencontainers.image.revision=$REV
ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+g${REV}
COPY . ./
RUN source /opt/afd-full-a3/tests/npu/recovery_a3/cann.sh && \
    python -m pip install --no-cache-dir "setuptools-scm>=8" "pybind11>=2.12" wheel "pytest>=7" "httpx>=0.27" && \
    AFD_BUILD_ASCEND_OPS=1 AFD_SKIP_ACLNN_BUILD=0 AFD_CAM_V2_ENABLE=0 SOC_VERSION=910c MAX_JOBS=8 python setup.py build_ext --inplace && \
    AFD_BUILD_ASCEND_OPS=0 python -m pip install --no-build-isolation --no-deps -e . && \
    test -s afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libcust_opapi.so && \
    sha256sum afd_plugin/_C_ascend*.so afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libcust_opapi.so > /opt/afd-full-a3/native.sha256
ENTRYPOINT ["/bin/bash", "/opt/afd-full-a3/tests/npu/recovery_a3/inside.sh"]
