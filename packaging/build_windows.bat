@echo off
rem DocuPriv - Windows build.
rem Run from the build kit folder (made by scripts/make_build_kit.py on the development machine).
rem Needs Python 3.13 x64 (python.org installer, "py" launcher) and Internet for the first pip
rem install. The produced application itself needs neither Python nor Internet.
setlocal
cd /d "%~dp0"

py -3.13 --version >nul 2>&1
if errorlevel 1 (
  echo [DocuPriv] Python 3.13 x64 introuvable. Installez-le depuis python.org puis relancez.
  exit /b 1
)

if not exist .venv-build (
  echo [DocuPriv] Creation de l'environnement de build...
  py -3.13 -m venv .venv-build || exit /b 1
)
call .venv-build\Scripts\activate.bat || exit /b 1
python -m pip install --upgrade pip || exit /b 1
python -m pip install -r requirements-build.txt || exit /b 1

echo [DocuPriv] Compilation PyInstaller...
pyinstaller --noconfirm --clean docupriv.spec || exit /b 1

echo [DocuPriv] Auto-test de l'application compilee (sans fenetre)...
if exist selftest-home rmdir /s /q selftest-home
set "DOCUPRIV_HOME=%CD%\selftest-home"
start "" /wait "dist\DocuPriv\DocuPriv.exe" --selftest
set "SELFTEST_EXIT=%errorlevel%"
set "DOCUPRIV_HOME="
type selftest-home\logs\selftest.json
if exist selftest-home\logs\error.log type selftest-home\logs\error.log
if not "%SELFTEST_EXIT%"=="0" (
  echo [DocuPriv] ECHEC de l'auto-test. Rien n'est archive.
  exit /b 1
)

echo [DocuPriv] Archive zip...
if exist DocuPriv-windows-x64.zip del DocuPriv-windows-x64.zip
powershell -NoProfile -Command "Compress-Archive -Path 'dist\DocuPriv' -DestinationPath 'DocuPriv-windows-x64.zip'" || exit /b 1

echo.
echo [DocuPriv] Termine : dist\DocuPriv\DocuPriv.exe et DocuPriv-windows-x64.zip
endlocal
