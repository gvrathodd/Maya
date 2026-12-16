from fastmcp import FastMCP

from maya.skills import apps, media, system

hub = FastMCP("maya")
for skill in (system, apps, media):
    hub.mount(skill.mcp)  # a new capability = one new file + one name here
