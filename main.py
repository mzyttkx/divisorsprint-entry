#!/usr/bin/env python3
"""sigma(X), sum of all positive divisors, for up to 128 integers < 2^62.

Reads /input/<id>.in, writes /output/<id>.out (stdin/stdout locally).
Method: strip small primes with batched-gcd primorial blocks, decide
primality with the 7-base deterministic Miller-Rabin set for < 2^64,
split hard composites with Pollard-Brent rho, sigma from factorisation.
"""
import os
import sys
from math import gcd, isqrt

# Primes below 100 packed into primorial blocks under 2^62, so one gcd
# per block tells whether any of its primes divide the remainder.
# (Benchmarked on p2-full: limit 100 beat 1000 and 10000; rho handles
# any leftover factor above 100 quickly.)
def _blocks(limit=100):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    blocks, cur, members = [], 1, []
    for p in range(2, limit + 1):
        if not sieve[p]:
            continue
        if cur > (1 << 62) // p:
            blocks.append((cur, members))
            cur, members = 1, []
        cur *= p
        members.append(p)
    if members:
        blocks.append((cur, members))
    return blocks

BLOCKS = _blocks()
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True

def rho(n):
    """A nontrivial factor of composite n; deterministic seeds from n."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    y = n % 1000003 + 2
    c = n % 999983 + 1
    while True:
        g = r = q = 1
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(256, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = gcd(q, n)
                k += 256
            r <<= 1
            if r > (1 << 22):
                break
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
        if 1 < g < n:
            return g
        c += 1
        y = (y + 1) % n

def _iroot(n, k):
    """Floor of the k-th root of n, by binary search on bit length."""
    if n < 2:
        return n
    lo, hi = 1, 1 << ((n.bit_length() + k - 1) // k + 1)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pow(mid, k) <= n:
            lo = mid
        else:
            hi = mid
    return lo

def _perfect_power(n):
    """(base, exponent) if n is a perfect power, else None.

    Only prime exponents need testing: a composite exponent's power
    is also a power with any prime divisor of that exponent. Prime
    powers are rho's slowest case (the factor it hunts is large),
    so peeling them off here first is a straight win.
    """
    for k in (61, 59, 53, 47, 43, 41, 37, 31, 29, 23, 19, 17,
              13, 11, 7, 5, 3, 2):
        if (1 << k) > n:
            continue
        r = _iroot(n, k)
        if r > 1 and pow(r, k) == n:
            return r, k
    return None

def factor(n, out):
    if n == 1:
        return
    if is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    r = isqrt(n)
    if r * r == n:
        factor(r, out)
        factor(r, out)
        return
    pp = _perfect_power(n)
    if pp is not None:
        base, exp = pp
        sub = {}
        factor(base, sub)
        for p, e in sub.items():
            out[p] = out.get(p, 0) + e * exp
        return
    d = rho(n)
    factor(d, out)
    factor(n // d, out)

def sigma(x):
    fac = {}
    n = x
    for block, members in BLOCKS:
        if n == 1:
            break
        if gcd(n, block) == 1:
            continue
        for p in members:
            if p * p > n:
                break
            while n % p == 0:
                fac[p] = fac.get(p, 0) + 1
                n //= p
    if n > 1:
        factor(n, fac)
    total = 1
    for p, e in fac.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    return total

def solve(data):
    nums = data.split()
    if not nums:
        return b""
    xs = [int(t) for t in nums[1:1 + int(nums[0])]]
    cache = {}
    lines = []
    for x in xs:
        v = cache.get(x)
        if v is None:
            v = sigma(x)
            cache[x] = v
        lines.append(str(v))
    return ("\n".join(lines) + "\n").encode()

def main():
    names = []
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        pass
    if names:
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as f:
            out = solve(f.read())
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "wb") as f:
            f.write(out)
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))

if __name__ == "__main__":
    main()
