from fastmcp import FastMCP

from maya.skills import apps, files, media, notes, system, web

hub = FastMCP("maya")
for skill in (system, apps, media, files, web, notes):
    hub.mount(skill.mcp)  # a new capability = one new file + one name here
