CC      ?= cc
AR      ?= ar
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Werror -pedantic
POSIX_FLAGS := -D_POSIX_C_SOURCE=200809L
ASAN_FLAGS  := -std=c99 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-omit-frame-pointer

.PHONY: all test test-asan test-port clean

all: liboecp.a test_oecp oecp-shm-cli

# C11 is the portable floor for the Win32 scaffold. Existing objects stay C99.
PORT_CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -pedantic

test-port: test_oecp_port.c oecp_port.h
	$(CC) $(PORT_CFLAGS) -o test_oecp_port test_oecp_port.c
	./test_oecp_port
	$(CC) $(PORT_CFLAGS) -D_WIN32 -o test_oecp_port_win32 test_oecp_port.c
	./test_oecp_port_win32

oecp.o: oecp.c oecp.h
	$(CC) $(CFLAGS) -fPIC -c -o $@ $<

oecp_shm.o: oecp_shm.c oecp_shm.h oecp.h
	$(CC) $(CFLAGS) $(POSIX_FLAGS) -fPIC -c -o $@ $<

liboecp.a: oecp.o oecp_shm.o
	$(AR) rcs $@ $^

test_oecp: test_oecp.c oecp.o oecp_shm.o oecp.h oecp_shm.h
	$(CC) $(CFLAGS) $(POSIX_FLAGS) -o $@ test_oecp.c oecp.o oecp_shm.o

# C99 CLI sibling of splice-core's oecp-shm-tool — the C99 leg of the
# three-language cxl_shm round-trip parity test.
oecp-shm-cli: oecp_shm_cli.c oecp.o oecp_shm.o oecp.h oecp_shm.h
	$(CC) $(CFLAGS) $(POSIX_FLAGS) -o $@ oecp_shm_cli.c oecp.o oecp_shm.o

test: test_oecp
	./test_oecp

test-asan: test_oecp.c oecp.c oecp_shm.c oecp.h oecp_shm.h
	$(CC) $(ASAN_FLAGS) $(POSIX_FLAGS) -o test_oecp_asan test_oecp.c oecp.c oecp_shm.c
	@if command -v setarch >/dev/null 2>&1; then \
	    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 setarch $$(uname -m) -R ./test_oecp_asan; \
	else \
	    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ./test_oecp_asan; \
	fi

clean:
	rm -f oecp.o oecp_shm.o liboecp.a liboecp.so test_oecp test_oecp_asan oecp-shm-cli test_oecp_port test_oecp_port_win32
