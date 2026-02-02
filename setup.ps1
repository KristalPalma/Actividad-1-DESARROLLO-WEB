# RAG System - Setup Script (Windows PowerShell)
# Este script configura el entorno para ejecutar el sistema RAG

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "RAG SYSTEM - Setup Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Paso 1: Verificar Python
Write-Host "[1/4] Verificando Python..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ Python encontrado: $pythonVersion" -ForegroundColor Green
} else {
    Write-Host "✗ Python no encontrado. Por favor instala Python 3.8 o superior." -ForegroundColor Red
    exit 1
}

# Paso 2: Crear entorno virtual
Write-Host ""
Write-Host "[2/4] Creando entorno virtual..." -ForegroundColor Yellow

if (-Not (Test-Path "venv")) {
    python -m venv venv
    Write-Host "✓ Entorno virtual creado" -ForegroundColor Green
} else {
    Write-Host "✓ Entorno virtual ya existe" -ForegroundColor Green
}

# Paso 3: Activar entorno virtual
Write-Host ""
Write-Host "[3/4] Activando entorno virtual..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1
Write-Host "✓ Entorno virtual activado" -ForegroundColor Green

# Paso 4: Instalar dependencias
Write-Host ""
Write-Host "[4/4] Instalando dependencias..." -ForegroundColor Yellow
pip install --upgrade pip
pip install -r requirements.txt
Write-Host "✓ Dependencias instaladas" -ForegroundColor Green

# Crear estructura de directorios
Write-Host ""
Write-Host "Creando estructura de directorios..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path ".\documents" | Out-Null
New-Item -ItemType Directory -Force -Path ".\logs" | Out-Null
New-Item -ItemType Directory -Force -Path ".\metadata" | Out-Null
Write-Host "✓ Directorios creados" -ForegroundColor Green

# Crear .env si no existe
Write-Host ""
Write-Host "Configurando archivo .env..." -ForegroundColor Yellow
if (-Not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "✓ Archivo .env creado (personaliza si es necesario)" -ForegroundColor Green
} else {
    Write-Host "✓ Archivo .env ya existe" -ForegroundColor Green
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "✓ SETUP COMPLETADO" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Próximos pasos:" -ForegroundColor Cyan
Write-Host "1. Personaliza .env si es necesario"
Write-Host "2. Coloca documentos en ./documents/"
Write-Host "3. Ejecuta: python demo.py"
Write-Host ""
Write-Host "Documentación: Lee README.md para más información"
Write-Host ""
