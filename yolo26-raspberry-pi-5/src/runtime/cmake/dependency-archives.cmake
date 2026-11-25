# Include to configure FetchContent, or run with cmake -P to prepare Debian build inputs.
macro(yolo26n_archive name url sha256)
  if(YOLO26N_ARCHIVE_DIR)
    set(location "${YOLO26N_ARCHIVE_DIR}/${name}.tar.gz")
    if(CMAKE_SCRIPT_MODE_FILE)
      file(DOWNLOAD "${url}" "${location}" EXPECTED_HASH "SHA256=${sha256}" TLS_VERIFY ON)
    endif()
  else()
    set(location "${url}")
  endif()
  set(${name}_archive URL "${location}" URL_HASH "SHA256=${sha256}")
endmacro()

yolo26n_archive(cpuinfo
  https://codeload.github.com/pytorch/cpuinfo/tar.gz/f9a03241f8c3d4ed0c9728f5d70bff873d43d4e0
  90e3f1a6c3671a0f94259a1e35ad0524ec9d6a8e9275aeb1e3af502341b9eb0e)
yolo26n_archive(fxdiv
  https://codeload.github.com/Maratyszcza/FXdiv/tar.gz/b408327ac2a15ec3e43352421954f5b1967701d1
  9ccf554541666b5c089ad5dd465141d671c99971f36d72f313652f5c49ffce14)
yolo26n_archive(pthreadpool
  https://codeload.github.com/google/pthreadpool/tar.gz/a56dcd79c699366e7ac6466792c3025883ff7704
  0663f88fbfc3e7e2c3e2522e18a460af94367aade7a5caf20b037b2eb7940173)
yolo26n_archive(xnnpack
  https://codeload.github.com/google/XNNPACK/tar.gz/1adaa7c709d4839d29e1f219cb962b01c9e6a905
  a101582c57d3d45f9fdb4d89b7aad7b9dbe4b488b429ccde483e199d564a9c41)
