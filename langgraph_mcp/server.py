from __future__ import annotations
from fastmcp import FastMCP

mcp = FastMCP("arith")

def _as_number(x):
    # accept ints/floats or numeric strings; raise clean errors 
    if isinstance(x, (int, float)):
        return float(x)
    elif isinstance(x, str):
        return float(x.strip())
    raise TypeError("Expected int/float or numeric string ONLY!!")

@mcp.tool
async def add(a: float, b: float) -> float:
    """Return a+b"""
    return _as_number(a) + _as_number(b)

@mcp.tool
async def subtract(a: float, b: float) -> float:
    """Return a-b"""
    return _as_number(a) - _as_number(b)

@mcp.tool
async def multiply(a: float, b: float) -> float:
    """Return a*b"""
    return _as_number(a) * _as_number(b)

@mcp.tool
async def divide(a: float, b: float) -> float:
    """Return a/b if b != 0"""
    a = _as_number(a) 
    b = _as_number(b)
    if b == 0:
        raise ZeroDivisionError("Division by zero not possible")
    return a/b

@mcp.tool
async def power(a: float, b: float) -> float:
    """Return a**b"""
    return _as_number(a) ** _as_number(b)

@mcp.tool
async def modulus(a: float, b: float) -> float:
    """Return a%b if b != 0"""
    a = _as_number(a) 
    b = _as_number(b)
    if b == 0:
        raise ZeroDivisionError("Division by zero not possible")
    return a%b

if __name__ == "__main__":
    mcp.run()