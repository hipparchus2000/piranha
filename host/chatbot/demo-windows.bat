@echo off
cd /d %~dp0
py -m piranha_host.cli --demo
py -m piranha_host.cli --perf
pause
