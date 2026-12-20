@echo off
::============================================================
:: NOME DO SCRIPT  : run.bat
:: VERSAO          : 2.0.1
:: AUTOR           : NIOS Team
:: DATA CRIACAO    : 06/12/2026
:: DESCRICAO       : Painel de Controle do NIOS v2.0
:: PERMISSOES      : Usuario comum
:: COMPATIBILIDADE : Windows 10+
::============================================================

:: CONFIGURACOES INICIAIS
setlocal EnableDelayedExpansion
chcp 65001 >nul 2>&1
title NIOS v2.0 - Painel de Controle

:: VARIAVEIS GLOBAIS
set "SCRIPT_DIR=%~dp0"
set "LOG_DIR=%SCRIPT_DIR%logs"
set "RC=0"
set "QUIT=0"
set "INTERATIVO=0"
if "%~1"=="" set "INTERATIVO=1"

:: SEMPRE EXECUTAR A PARTIR DA RAIZ DO PROJETO
pushd "%SCRIPT_DIR%"

:: DATA (PowerShell no lugar de wmic, que foi removido do Windows 11 recente)
set "DATA="
for /f %%A in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd" 2^>nul') do set "DATA=%%A"
if not defined DATA set "DATA=sem-data"
set "LOG_FILE=%LOG_DIR%\run_%DATA%.log"

:: VERIFICACOES PRE-EXECUCAO
call :CHECK_PYTHON
if errorlevel 1 (
    popd
    endlocal & exit /b 1
)
call :INIT_LOG

:: EXECUCAO PRINCIPAL
if "%INTERATIVO%"=="1" (
    call :MAIN
) else (
    call :RUN_COMMAND "%~1"
)

call :LOG "INFO" "=== NIOS v2.0 Painel de Controle finalizado (codigo: !RC!) ==="
popd
endlocal & exit /b %RC%

::============================================================
:MAIN
::============================================================
call :CLS
call :SHOW_HEADER
call :SHOW_MENU
set "OPC="
set /p "OPC=Escolha uma opcao: "
call :DISPATCH "!OPC!"
if "!QUIT!"=="1" (
    echo.
    echo   Obrigado por usar o NIOS v2.0!
    goto :EOF
)
goto :MAIN

::============================================================
:RUN_COMMAND
::============================================================
call :LOG "DEBUG" "Comando recebido: %~1"
call :DISPATCH "%~1"
goto :EOF

::============================================================
:DISPATCH
::============================================================
:: Converte numeros em nomes de comando e executa a rotina.
set "CMD=%~1"
for %%A in ("1=install" "2=test" "3=validate" "4=simulator" "5=dashboard" "6=train-neural" "7=train-slm" "8=status" "9=clean" "10=logs" "11=help" "12=exit") do (
    for /f "tokens=1,2 delims==" %%B in (%%A) do (
        if "!CMD!"=="%%B" set "CMD=%%C"
    )
)

if /i "!CMD!"=="install"      ( call :INSTALL_DEPS    & goto :EOF )
if /i "!CMD!"=="test"         ( call :RUN_TESTS       & goto :EOF )
if /i "!CMD!"=="validate"     ( call :VALIDATE_CODE   & goto :EOF )
if /i "!CMD!"=="simulator"    ( call :RUN_SIMULATOR   & goto :EOF )
if /i "!CMD!"=="dashboard"    ( call :RUN_DASHBOARD   & goto :EOF )
if /i "!CMD!"=="train-neural" ( call :TRAIN_NEURAL    & goto :EOF )
if /i "!CMD!"=="train-slm"    ( call :TRAIN_SLM       & goto :EOF )
if /i "!CMD!"=="status"       ( call :SYSTEM_STATUS   & goto :EOF )
if /i "!CMD!"=="clean"        ( call :CLEAR_CACHE     & goto :EOF )
if /i "!CMD!"=="logs"         ( call :VIEW_LOGS       & goto :EOF )
if /i "!CMD!"=="help"         ( call :SHOW_HELP       & goto :EOF )
if /i "!CMD!"=="exit"         ( set "QUIT=1"          & goto :EOF )

:: Comando desconhecido
set "RC=1"
call :LOG "ERRO" "Comando desconhecido: !CMD!"
echo.
echo [ERRO] Comando ou opcao desconhecida: !CMD!
echo        Use "run.bat help" para ver os comandos disponiveis.
call :PAUSAR
goto :EOF

::============================================================
:CHECK_PYTHON
::============================================================
where python >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao encontrado no PATH.
    echo Instale o Python em https://python.org
    call :PAUSAR
    exit /b 1
)
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao responde corretamente.
    call :PAUSAR
    exit /b 1
)
exit /b 0

::============================================================
:INIT_LOG
::============================================================
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
call :LOG "INFO" "=== NIOS v2.0 Painel de Controle iniciado ==="
goto :EOF

::============================================================
:LOG
::============================================================
set "NIVEL=%~1"
set "MSG=%~2"
set "AGORA=%TIME: =0%"
>>"%LOG_FILE%" echo [%DATA% %AGORA:~0,8%] [%NIVEL%] %MSG%
goto :EOF

::============================================================
:CLS
::============================================================
if "%INTERATIVO%"=="1" cls
goto :EOF

::============================================================
:PAUSAR
::============================================================
if "%INTERATIVO%"=="1" pause
goto :EOF

::============================================================
:SHOW_HEADER
::============================================================
set "AGORA=%TIME: =0%"
echo.
echo ============================================================
echo   NIOS v2.0 - Neural Interface Operating System
echo   Painel de Controle
echo ============================================================
echo   Diretorio: %SCRIPT_DIR%
echo   Data/Hora: %DATA% %AGORA:~0,8%
echo ============================================================
echo.
goto :EOF

::============================================================
:SHOW_MENU
::============================================================
echo   [1] Instalar dependencias
echo   [2] Rodar testes (pytest)
echo   [3] Validar codigo (ruff + mypy)
echo   [4] Rodar demo sintetica (Meta-BCI)
echo   [5] Iniciar Dashboard Streamlit
echo   [6] Treinar modelo Motor Imagery v2
echo   [7] Treinar modelo SLM
echo   [8] Status do sistema
echo   [9] Limpar cache Python
echo   [10] Ver logs
echo   [11] Ajuda
echo   [12] Sair
echo.
goto :EOF

::============================================================
:TITULO
::============================================================
:: Uso: call :TITULO "TEXTO DO TITULO"
call :CLS
call :SHOW_HEADER
echo   ============================================================
echo   %~1
echo   ============================================================
echo.
goto :EOF

::============================================================
:INSTALL_DEPS
::============================================================
call :TITULO "INSTALACAO DE DEPENDENCIAS"
call :LOG "INFO" "Instalando dependencias..."
python -m pip install -e ".[dev]"
if errorlevel 1 (
    set "RC=1"
    call :LOG "ERRO" "Falha na instalacao de dependencias."
    echo.
    echo [ERRO] Falha ao instalar dependencias.
    call :PAUSAR
    goto :EOF
)
call :LOG "INFO" "Dependencias instaladas com sucesso."
echo.
echo [OK] Dependencias instaladas com sucesso.
call :PAUSAR
goto :EOF

::============================================================
:RUN_TESTS
::============================================================
call :TITULO "RODANDO TESTES (pytest)"
call :LOG "INFO" "Executando testes pytest..."
python -m pytest tests/ -v
if errorlevel 1 (
    set "RC=1"
    call :LOG "ERRO" "Testes falharam."
    echo.
    echo [ERRO] Alguns testes falharam.
    call :PAUSAR
    goto :EOF
)
call :LOG "INFO" "Todos os testes passaram."
echo.
echo [OK] Todos os testes passaram.
call :PAUSAR
goto :EOF

::============================================================
:VALIDATE_CODE
::============================================================
call :TITULO "VALIDACAO DE CODIGO (ruff + mypy)"
set "FALHOU=0"

call :LOG "INFO" "Validando codigo com ruff..."
python -m ruff check src/ tests/ scripts/ dashboard.py
if errorlevel 1 (
    set "FALHOU=1"
    call :LOG "ERRO" "Ruff encontrou problemas."
    echo.
    echo [AVISO] Ruff encontrou problemas de estilo.
)

call :LOG "INFO" "Validando codigo com mypy..."
python -m mypy src/
if errorlevel 1 (
    set "FALHOU=1"
    call :LOG "ERRO" "Mypy encontrou problemas de tipo."
    echo.
    echo [AVISO] Mypy encontrou problemas de tipo.
)

echo.
if "!FALHOU!"=="1" (
    set "RC=1"
    call :LOG "ERRO" "Validacao concluida com problemas."
    echo [ERRO] Validacao concluida com problemas.
) else (
    call :LOG "INFO" "Validacao concluida sem problemas."
    echo [OK] Validacao concluida sem problemas.
)
call :PAUSAR
goto :EOF

::============================================================
:RUN_SIMULATOR
::============================================================
call :TITULO "DEMO SINTETICA META-BCI"
call :LOG "INFO" "Iniciando demo sintetica..."
python scripts/demo_meta_bci.py
if errorlevel 1 (
    set "RC=1"
    call :LOG "ERRO" "Falha ao executar demo sintetica."
    echo.
    echo [ERRO] Falha ao executar demo sintetica.
    call :PAUSAR
    goto :EOF
)
call :LOG "INFO" "Demo sintetica executada com sucesso."
echo.
echo [OK] Demo sintetica executada com sucesso.
call :PAUSAR
goto :EOF

::============================================================
:RUN_DASHBOARD
::============================================================
call :TITULO "DASHBOARD STREAMLIT"
call :LOG "INFO" "Iniciando dashboard Streamlit..."
echo   Iniciando em http://localhost:8501
echo   Pressione Ctrl+C para parar o dashboard.
echo.
:: Garante o import de `nios` mesmo sem `pip install -e .`.
set "PYTHONPATH=%SCRIPT_DIR%src;%PYTHONPATH%"
python -m streamlit run dashboard.py
if errorlevel 1 (
    set "RC=1"
    call :LOG "ERRO" "Falha ao iniciar dashboard."
    echo.
    echo [ERRO] Falha ao iniciar dashboard.
    call :PAUSAR
    goto :EOF
)
call :LOG "INFO" "Dashboard encerrado."
goto :EOF

::============================================================
:TRAIN_NEURAL
::============================================================
call :TITULO "TREINAMENTO MODELO MOTOR IMAGERY V2"
call :LOG "INFO" "Treinando modelo Motor Imagery v2..."
python scripts/train_motor_imagery_v2_onnx.py
if errorlevel 1 (
    set "RC=1"
    call :LOG "ERRO" "Falha no treinamento do Motor Imagery v2."
    echo.
    echo [ERRO] Falha no treinamento do Motor Imagery v2.
    call :PAUSAR
    goto :EOF
)
call :LOG "INFO" "Modelo Motor Imagery v2 treinado com sucesso."
echo.
echo [OK] Modelo Motor Imagery v2 treinado com sucesso.
call :PAUSAR
goto :EOF

::============================================================
:TRAIN_SLM
::============================================================
call :TITULO "TREINAMENTO MODELO SLM (Linguagem)"
call :LOG "INFO" "Treinando modelo SLM..."
python scripts/train_language_slm.py
if errorlevel 1 (
    set "RC=1"
    call :LOG "ERRO" "Falha no treinamento do SLM."
    echo.
    echo [ERRO] Falha no treinamento do SLM.
    call :PAUSAR
    goto :EOF
)
call :LOG "INFO" "Modelo SLM treinado com sucesso."
echo.
echo [OK] Modelo SLM treinado com sucesso.
call :PAUSAR
goto :EOF

::============================================================
:SYSTEM_STATUS
::============================================================
call :TITULO "STATUS DO SISTEMA NIOS v2.0"
call :LOG "INFO" "Verificando status do sistema..."
echo   [Python]
python --version
echo.
echo   [Pacotes instalados]
python -m pip list 2>nul | findstr /i "nios"
echo.
echo   [Estrutura de pastas]
if exist "src\nios" (
    dir /b /ad src\nios
) else (
    echo   [FALTA] src\nios
)
echo.
echo   [Modelos treinados]
if exist "models\neural_decoder.joblib" (
    echo   [OK] neural_decoder.joblib
) else (
    echo   [FALTA] neural_decoder.joblib
)
if exist "models\language_slm.onnx" (
    echo   [OK] language_slm.onnx
) else (
    echo   [FALTA] language_slm.onnx
)
echo.
call :LOG "INFO" "Status verificado."
call :PAUSAR
goto :EOF

::============================================================
:CLEAR_CACHE
::============================================================
call :TITULO "LIMPAR CACHE PYTHON"
call :LOG "INFO" "Limpando cache Python..."
for /d /r %%D in (__pycache__) do if exist "%%D" rmdir /s /q "%%D" 2>nul
del /s /q *.pyc 2>nul
call :LOG "INFO" "Cache limpo com sucesso."
echo.
echo [OK] Cache limpo com sucesso.
call :PAUSAR
goto :EOF

::============================================================
:VIEW_LOGS
::============================================================
call :TITULO "LOGS DO SISTEMA"
if exist "%LOG_FILE%" (
    type "%LOG_FILE%"
) else (
    echo   Nenhum log encontrado.
)
echo.
call :PAUSAR
goto :EOF

::============================================================
:SHOW_HELP
::============================================================
call :TITULO "AJUDA - NIOS v2.0 Painel de Controle"
echo   Uso: run.bat [comando]
echo.
echo   Comandos disponiveis:
echo     install      - Instalar dependencias
echo     test         - Rodar testes pytest
echo     validate     - Validar codigo (ruff + mypy)
echo     simulator    - Rodar simulador neural
echo     dashboard    - Iniciar Dashboard Streamlit
echo     train-neural - Treinar modelo Neural Decoder
echo     train-slm    - Treinar modelo SLM
echo     status       - Status do sistema
echo     clean        - Limpar cache Python
echo     logs         - Ver logs
echo     help         - Esta ajuda
echo.
echo   Numeros 1-12 tambem sao aceitos (veja o menu interativo).
echo.
echo   Sem comando: abre o menu interativo.
echo.
call :PAUSAR
goto :EOF