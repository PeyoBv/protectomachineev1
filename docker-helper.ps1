# ==========================================
# Docker Helper Script para Windows PowerShell
# ==========================================
# Script de utilidad para gestionar contenedores Docker del proyecto Kedro
# Uso: .\docker-helper.ps1 [comando]

param(
    [Parameter(Position=0)]
    [ValidateSet('build', 'run', 'viz', 'jupyter', 'test', 'shell', 'clean', 'logs', 'stats', 'help')]
    [string]$Command = 'help',
    
    [Parameter(Position=1)]
    [string]$Pipeline = 'all_classification'
)

$IMAGE_NAME = "protectomachineev1"
$IMAGE_TAG = "latest"
$FULL_IMAGE = "${IMAGE_NAME}:${IMAGE_TAG}"

function Show-Help {
    Write-Host "`n🐳 Docker Helper - Proyecto Kedro ML Airbnb`n" -ForegroundColor Cyan
    Write-Host "Uso: .\docker-helper.ps1 [comando] [opciones]`n" -ForegroundColor Yellow
    Write-Host "Comandos disponibles:" -ForegroundColor Green
    Write-Host "  build      - Construir la imagen Docker"
    Write-Host "  run        - Ejecutar pipeline (default: all_classification)"
    Write-Host "  viz        - Iniciar Kedro-Viz en http://localhost:4141"
    Write-Host "  jupyter    - Iniciar Jupyter Lab en http://localhost:8888"
    Write-Host "  test       - Ejecutar tests del proyecto"
    Write-Host "  shell      - Abrir shell interactivo en el contenedor"
    Write-Host "  clean      - Limpiar contenedores e imágenes no usadas"
    Write-Host "  logs       - Ver logs de contenedores activos"
    Write-Host "  stats      - Ver estadísticas de recursos"
    Write-Host "  help       - Mostrar esta ayuda"
    Write-Host "`nEjemplos:" -ForegroundColor Yellow
    Write-Host "  .\docker-helper.ps1 build"
    Write-Host "  .\docker-helper.ps1 run data_science"
    Write-Host "  .\docker-helper.ps1 viz"
    Write-Host "  .\docker-helper.ps1 test`n"
}

function Build-Image {
    Write-Host "`n🔨 Construyendo imagen Docker...`n" -ForegroundColor Cyan
    docker build -t $FULL_IMAGE .
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`n✅ Imagen construida exitosamente: $FULL_IMAGE`n" -ForegroundColor Green
        docker images $IMAGE_NAME
    } else {
        Write-Host "`n❌ Error al construir la imagen`n" -ForegroundColor Red
    }
}

function Run-Pipeline {
    param([string]$PipelineName)
    
    Write-Host "`n🚀 Ejecutando pipeline: $PipelineName`n" -ForegroundColor Cyan
    
    docker run --rm `
        -v "${PWD}\data:/app/data" `
        $FULL_IMAGE `
        kedro run --pipeline=$PipelineName
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`n✅ Pipeline completado exitosamente`n" -ForegroundColor Green
    } else {
        Write-Host "`n❌ Error al ejecutar el pipeline`n" -ForegroundColor Red
    }
}

function Start-Viz {
    Write-Host "`n📊 Iniciando Kedro-Viz...`n" -ForegroundColor Cyan
    Write-Host "🌐 Accede a: http://localhost:4141`n" -ForegroundColor Yellow
    
    docker run --rm `
        --name kedro-viz `
        -p 4141:4141 `
        -v "${PWD}\data:/app/data:ro" `
        -v "${PWD}\conf:/app/conf:ro" `
        $FULL_IMAGE `
        kedro viz run --host=0.0.0.0 --port=4141 --no-browser
}

function Start-Jupyter {
    Write-Host "`n📓 Iniciando Jupyter Lab...`n" -ForegroundColor Cyan
    Write-Host "🌐 Accede a: http://localhost:8888`n" -ForegroundColor Yellow
    Write-Host "⚠️  Copia el token que aparece en los logs`n" -ForegroundColor Yellow
    
    docker run --rm `
        --name kedro-jupyter `
        -p 8888:8888 `
        -v "${PWD}\notebooks:/app/notebooks" `
        -v "${PWD}\data:/app/data" `
        -v "${PWD}\conf:/app/conf" `
        $FULL_IMAGE `
        kedro jupyter lab --ip=0.0.0.0 --port=8888 --allow-root --no-browser
}

function Run-Tests {
    Write-Host "`n🧪 Ejecutando tests...`n" -ForegroundColor Cyan
    
    docker run --rm $FULL_IMAGE pytest tests/ -v
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`n✅ Todos los tests pasaron`n" -ForegroundColor Green
    } else {
        Write-Host "`n❌ Algunos tests fallaron`n" -ForegroundColor Red
    }
}

function Open-Shell {
    Write-Host "`n🐚 Abriendo shell interactivo...`n" -ForegroundColor Cyan
    Write-Host "💡 Tip: Usa 'exit' para salir`n" -ForegroundColor Yellow
    
    docker run -it --rm `
        -v "${PWD}\data:/app/data" `
        $FULL_IMAGE `
        bash
}

function Clean-Docker {
    Write-Host "`n🧹 Limpiando recursos Docker...`n" -ForegroundColor Cyan
    
    Write-Host "Deteniendo contenedores..." -ForegroundColor Yellow
    docker stop $(docker ps -q) 2>$null
    
    Write-Host "Eliminando contenedores detenidos..." -ForegroundColor Yellow
    docker container prune -f
    
    Write-Host "Eliminando imágenes sin usar..." -ForegroundColor Yellow
    docker image prune -f
    
    Write-Host "`n✅ Limpieza completada`n" -ForegroundColor Green
    Show-Stats
}

function Show-Logs {
    Write-Host "`n📋 Logs de contenedores activos:`n" -ForegroundColor Cyan
    
    $containers = docker ps --format "{{.Names}}"
    
    if ($containers) {
        foreach ($container in $containers) {
            Write-Host "`n=== Logs de: $container ===" -ForegroundColor Yellow
            docker logs --tail 50 $container
        }
    } else {
        Write-Host "No hay contenedores activos`n" -ForegroundColor Yellow
    }
}

function Show-Stats {
    Write-Host "`n📊 Estadísticas de recursos:`n" -ForegroundColor Cyan
    
    Write-Host "Imágenes:" -ForegroundColor Yellow
    docker images $IMAGE_NAME
    
    Write-Host "`nContenedores activos:" -ForegroundColor Yellow
    docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    
    Write-Host "`nUso de recursos:" -ForegroundColor Yellow
    docker stats --no-stream --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}"
}

# ==========================================
# MAIN
# ==========================================

switch ($Command) {
    'build'   { Build-Image }
    'run'     { Run-Pipeline -PipelineName $Pipeline }
    'viz'     { Start-Viz }
    'jupyter' { Start-Jupyter }
    'test'    { Run-Tests }
    'shell'   { Open-Shell }
    'clean'   { Clean-Docker }
    'logs'    { Show-Logs }
    'stats'   { Show-Stats }
    'help'    { Show-Help }
    default   { Show-Help }
}
