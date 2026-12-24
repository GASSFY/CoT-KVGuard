"""Linux-only, fail-closed isolated interpreter for one code test."""
import sys, os, ctypes, resource, json, io, math, itertools, bisect, heapq, collections
import functools, typing, operator, re, random, decimal, fractions, statistics, string
import copy, array, queue, dataclasses, inspect, enum, numbers, builtins, hashlib, types
import codecs, traceback, contextlib, pprint, struct, datetime, time, __future__


def isolate(root):
    lib=ctypes.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x80000000)
    if not ctx: raise RuntimeError('seccomp_init')
    for name in ('read write close fstat lseek brk mmap munmap mremap mprotect madvise '
                 'clock_gettime gettimeofday time getpid gettid getrandom futex '
                 'rt_sigreturn rt_sigprocmask rt_sigaction sigaltstack exit exit_group').split():
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr<0 or lib.seccomp_rule_add(ctx,0x7fff0000,nr,0)!=0:
            raise RuntimeError(name)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_CPU,(6,6))
    resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20))
    resource.setrlimit(resource.RLIMIT_FSIZE,(4<<20,4<<20))
    os.chroot(root)
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    if os.getuid()!=65534 or lib.seccomp_load(ctx)!=0:
        raise RuntimeError('isolation unavailable')


def main():
    code,fn,arg=json.loads(sys.stdin.buffer.readline())
    sys.stdin=sys.__stdin__=io.TextIOWrapper(io.BytesIO(sys.stdin.buffer.read()),encoding="utf8")
    isolate(sys.argv[1])
    sys.stderr.write('isolated\n')
    sys.stderr.flush()
    ns={'__name__':'__main__'}
    exec('from typing import *\nfrom collections import *\nfrom functools import *\nfrom math import *\nimport math, itertools, collections, heapq, bisect, functools',ns)
    exec(compile(code,'<submission>','exec'),ns)
    if fn:
        obj=ns['Solution']() if 'Solution' in ns else None
        func=getattr(obj,fn) if obj else ns[fn]
        print(json.dumps(func(*arg)))

if __name__=='__main__':main()
