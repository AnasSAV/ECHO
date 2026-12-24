#!/usr/bin/env python3
"""
Starts a program that can only use the files and ports it is given, with Linux' Landlock:

    sandbox.py --read /usr --write /srv/uploads --bind 8100 --connect 443 -- program arguments

ECHO reads files from strangers. If one of them ever got it to do something it shouldn't, the rest of
the account, such as SSH keys and access tokens, stays out of reach. Needs Linux 5.13 and no special
rights; ports are limited from Linux 6.7 on.
"""
import argparse
import ctypes
import os
import struct
import sys

CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
PATH, PORT = 1, 2
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1, 2, 4, 8
TRUNCATE, IOCTL_DEV = 1 << 14, 1 << 15
ON_FILES = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV
BIND, CONNECT = 1, 2
ABSTRACT_SOCKETS, SIGNALS = 1, 2

libc = ctypes.CDLL(None, use_errno=True)


def call(number, *args):
    result = libc.syscall(number, *args)
    if result < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--read", action="append", default=[], help="file or folder to read and run")
    parser.add_argument("--write", action="append", default=[], help="file or folder to read and change")
    parser.add_argument("--bind", action="append", default=[], type=int, help="port to listen on")
    parser.add_argument("--connect", action="append", default=[], type=int, help="port to connect to")
    parser.add_argument("command", nargs="+")
    wanted = parser.parse_args()

    try:
        version = call(CREATE_RULESET, None, ctypes.c_size_t(0), 1)
    except OSError as e:
        sys.exit(f"sandbox.py: this system has no Landlock ({e}). It needs Linux 5.13 or newer.")
    # What each version of Landlock can restrict
    files = (1 << 13) - 1
    if version >= 2:
        files |= 1 << 13
    if version >= 3:
        files |= TRUNCATE
    if version >= 5:
        files |= IOCTL_DEV
    ports = BIND | CONNECT if version >= 4 else 0
    scopes = ABSTRACT_SOCKETS | SIGNALS if version >= 6 else 0
    rules_for = struct.pack("QQQ", files, ports, scopes)[:24 if version >= 6 else 16 if version >= 4 else 8]
    ruleset = call(CREATE_RULESET, rules_for, ctypes.c_size_t(len(rules_for)), 0)

    for paths, access in ((wanted.read, EXECUTE | READ_FILE | READ_DIR), (wanted.write, files)):
        for path in paths:
            if not os.path.exists(path):
                continue
            allowed = access & files & (-1 if os.path.isdir(path) else ON_FILES)
            handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
            call(ADD_RULE, ruleset, PATH, struct.pack("=Qi", allowed, handle), 0)
            os.close(handle)
    if ports:
        for numbers, access in ((wanted.bind, BIND), (wanted.connect, CONNECT)):
            for number in numbers:
                call(ADD_RULE, ruleset, PORT, struct.pack("QQ", access, number), 0)

    PR_SET_NO_NEW_PRIVS = 38
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
        sys.exit("sandbox.py: could not give up new privileges")
    call(RESTRICT_SELF, ruleset, 0)
    os.close(ruleset)
    os.execvp(wanted.command[0], wanted.command)


main()
