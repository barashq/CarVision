@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if not exist "logs" mkdir "logs"
if not exist "python\python.exe" goto missing
if not exist "application\start.py" goto missing
"python\python.exe" -I -B -X utf8 -u "application\start.py" --stop
if errorlevel 1 goto failed
popd
exit /b 0
:missing
echo Нет файлов запуска. Распакуйте весь архив заново.
echo Missing python.exe or start.py>>"logs\errors.log"
:failed
echo %DATE% %TIME% Startup error>>logs\errors.log
echo Ошибка запуска. Проверьте logs\errors.log и README_RU.txt.
echo При ошибке DLL установите prerequisites\VC_redist.x64.exe.
pause
popd
exit /b 1
