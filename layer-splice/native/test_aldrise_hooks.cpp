#include "splice-singleton.h"
#include "splice-weight-cache.h"

#include <cassert>
#include <cstdio>
#include <cstring>

int main() {
    using splice_aldrise::singleton_rows;
    for (int rows = 0; rows <= 34; ++rows) {
        assert(singleton_rows(true, true, rows, true) == (rows >= 2 && rows <= 32));
        assert(!singleton_rows(false, true, rows, true));
        assert(!singleton_rows(true, false, rows, true));
        assert(!singleton_rows(true, true, rows, false));
    }
#ifdef __linux__
    FILE * file = std::tmpfile();
    assert(file != nullptr);
    const char sample[] = "resident weights";
    assert(std::fwrite(sample, 1, sizeof(sample), file) == sizeof(sample));
    assert(std::fflush(file) == 0);
    int fd = fileno(file);
    assert(!splice_aldrise::advise_weight_cache(-1));
    int pipe_fds[2];
    assert(pipe(pipe_fds) == 0);
    assert(!splice_aldrise::advise_weight_cache(pipe_fds[0]));
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    assert(splice_aldrise::advise_weight_cache(fd));
    assert(std::ftell(file) == static_cast<long>(sizeof(sample)));
    std::rewind(file);
    char bytes[sizeof(sample)];
    assert(std::fread(bytes, 1, sizeof(bytes), file) == sizeof(bytes));
    assert(std::memcmp(bytes, sample, sizeof(bytes)) == 0);
    std::fclose(file);
#endif
}
