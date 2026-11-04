#!/usr/bin/env python3
"""MCP server entry point (see llmseg/mcp_server.py). Register it with an absolute path:

    claude mcp add llmseg -- python /path/to/llmseg-code/mcp_server.py
"""
import sys

from llmseg.mcp_server import main

if __name__ == "__main__":
    sys.exit(main())
