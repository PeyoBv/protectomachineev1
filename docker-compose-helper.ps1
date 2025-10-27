# ==========================================
# Docker Compose Helper Script
# ==========================================
# Gestión simplificada de servicios Docker Compose
# Uso: .\docker-compose-helper.ps1 <comando>

param(
    [Parameter(Position=0)]
    [ValidateSet('up', 'down', 'restart', 'logs', 'status', 'clean', 'viz', 'airflow', 'jupyter', 'build', 'help')]
    [string]$Command = 'help',
    
    [Parameter(Position=1)]
    [string]$Service = ''
)

# Colores
$ColorInfo = 'Cyan'
$ColorSuccess = 'Green'
$ColorWarning = 'Yellow'
$ColorError = 'Red'

function Show-Help {
    Write-Host "`n🐳 Docker Compose Helper - Proyecto Kedro ML`n" -ForegroundColor $ColorInfo
    Write-Host "Comandos disponibles:" -ForegroundColor $ColorSuccess
    Write-Host "  up        - Iniciar todos los servicios" -ForegroundColor White
    Write-Host "  down      - Detener todos los servicios" -ForegroundColor White
    Write-Host "  restart   - Reiniciar servicios" -ForegroundColor White
    Write-Host "  logs      - Ver logs de servicios (Ctrl+C para salir)" -ForegroundColor White
    Write-Host "  status    - Ver estado de servicios" -ForegroundColor White
    Write-Host "  clean     - Limpiar volúmenes y contenedores" -ForegroundColor White
    Write-Host "  viz       - Iniciar solo Kedro-Viz" -ForegroundColor White
    Write-Host "  airflow   - Iniciar solo Airflow (webserver + scheduler + postgres)" -ForegroundColor White
    Write-Host "  jupyter   - Iniciar solo Jupyter Lab" -ForegroundColor White
    Write-Host "  build     - Reconstruir imágenes" -ForegroundColor White
    Write-Host "  help      - Mostrar esta ayuda" -ForegroundColor White
    
    Write-Host "`nServicios disponibles:" -ForegroundColor $ColorWarning
    Write-Host "  - kedro-app         (Pipeline ML)" -ForegroundColor White
    Write-Host "  - kedro-viz         (Visualización :4141)" -ForegroundColor White
    Write-Host "  - airflow-webserver (Airflow UI :8080)" -ForegroundColor White
    Write-Host "  - airflow-scheduler (Orquestador)" -ForegroundColor White
    Write-Host "  - airflow-init      (Inicialización)" -ForegroundColor White
    Write-Host "  - postgres          (Base de datos)" -ForegroundColor White
    Write-Host "  - jupyter           (Notebooks :8888)" -ForegroundColor White
    
    Write-Host "`nEjemplos de uso:" -ForegroundColor $ColorInfo
    Write-Host "  .\docker-compose-helper.ps1 up" -ForegroundColor White
    Write-Host "  .\docker-compose-helper.ps1 viz" -ForegroundColor White
    Write-Host "  .\docker-compose-helper.ps1 logs kedro-app" -ForegroundColor White
    Write-Host "  .\docker-compose-helper.ps1 status" -ForegroundColor White
    Write-Host ""
}

function Start-AllServices {
    Write-Host "`n🚀 Iniciando servicios...`n" -ForegroundColor $ColorInfo
    
    # Verificar si Docker está corriendo
    try {
        docker info | Out-Null
    } catch {
        Write-Host "❌ Error: Docker no está corriendo. Inicia Docker Desktop primero.`n" -ForegroundColor $ColorError
        exit 1
    }
    
    # Build imágenes si no existen
    Write-Host "📦 Construyendo imágenes..." -ForegroundColor $ColorWarning
    docker-compose build --quiet
    
    # Iniciar servicios
    Write-Host "`n🔧 Iniciando contenedores..." -ForegroundColor $ColorWarning
    docker-compose up -d
    
    # Esperar a que los servicios estén listos
    Write-Host "`n⏳ Esperando a que los servicios estén listos...`n" -ForegroundColor $ColorWarning
    Start-Sleep -Seconds 15
    
    # Mostrar estado
    docker-compose ps
    
    Write-Host "`n✅ Servicios iniciados!" -ForegroundColor $ColorSuccess
    Write-Host "`n🌐 URLs disponibles:" -ForegroundColor $ColorInfo
    Write-Host "  Kedro-Viz:  http://localhost:4141" -ForegroundColor White
    Write-Host "  Airflow UI: http://localhost:8080 (admin/admin)" -ForegroundColor White
    Write-Host "  Jupyter:    http://localhost:8888" -ForegroundColor White
    Write-Host ""
}

function Stop-Services {
    Write-Host "`n🛑 Deteniendo servicios...`n" -ForegroundColor $ColorInfo
    docker-compose down
    Write-Host "`n✅ Servicios detenidos`n" -ForegroundColor $ColorSuccess
}

function Restart-Services {
    if ($Service) {
        Write-Host "`n🔄 Reiniciando servicio: $Service...`n" -ForegroundColor $ColorInfo
        docker-compose restart $Service
    } else {
        Write-Host "`n🔄 Reiniciando todos los servicios...`n" -ForegroundColor $ColorInfo
        docker-compose restart
    }
    Write-Host "`n✅ Servicios reiniciados`n" -ForegroundColor $ColorSuccess
}

function Show-Logs {
    if ($Service) {
        Write-Host "`n📋 Mostrando logs de: $Service (Ctrl+C para salir)...`n" -ForegroundColor $ColorInfo
        docker-compose logs -f $Service
    } else {
        Write-Host "`n📋 Mostrando logs de todos los servicios (Ctrl+C para salir)...`n" -ForegroundColor $ColorInfo
        docker-compose logs -f
    }
}

function Show-Status {
    Write-Host "`n📊 Estado de servicios:`n" -ForegroundColor $ColorInfo
    docker-compose ps
    
    Write-Host "`n💾 Volúmenes:`n" -ForegroundColor $ColorInfo
    docker volume ls | Select-String "protectomachineev1"
    
    Write-Host "`n📈 Recursos consumidos:`n" -ForegroundColor $ColorInfo
    docker stats --no-stream --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}" | Select-String "kedro|airflow|postgres"
    Write-Host ""
}

function Clean-All {
    Write-Host "`n🧹 Limpiando recursos...`n" -ForegroundColor $ColorInfo
    
    $confirm = Read-Host "¿Desea eliminar TODOS los contenedores y volúmenes? (y/N)"
    if ($confirm -eq 'y' -or $confirm -eq 'Y') {
        Write-Host "`n⚠️  Eliminando contenedores y volúmenes..." -ForegroundColor $ColorWarning
        docker-compose down -v
        
        Write-Host "🗑️  Limpiando sistema Docker..." -ForegroundColor $ColorWarning
        docker system prune -f
        
        Write-Host "`n✅ Limpieza completada`n" -ForegroundColor $ColorSuccess
    } else {
        Write-Host "`n❌ Limpieza cancelada`n" -ForegroundColor $ColorWarning
    }
}

function Start-KedroViz {
    Write-Host "`n📊 Iniciando Kedro-Viz...`n" -ForegroundColor $ColorInfo
    docker-compose up -d kedro-viz
    
    Start-Sleep -Seconds 5
    
    Write-Host "`n✅ Kedro-Viz iniciado!" -ForegroundColor $ColorSuccess
    Write-Host "🌐 URL: http://localhost:4141`n" -ForegroundColor $ColorInfo
    
    # Intentar abrir en el navegador
    try {
        Start-Process "http://localhost:4141"
    } catch {
        Write-Host "⚠️  No se pudo abrir el navegador automáticamente" -ForegroundColor $ColorWarning
    }
}

function Start-Airflow {
    Write-Host "`n✈️  Iniciando Airflow...`n" -ForegroundColor $ColorInfo
    
    # Iniciar postgres primero
    Write-Host "🐘 Iniciando PostgreSQL..." -ForegroundColor $ColorWarning
    docker-compose up -d postgres
    Start-Sleep -Seconds 10
    
    # Inicializar Airflow
    Write-Host "🔧 Inicializando Airflow..." -ForegroundColor $ColorWarning
    docker-compose up -d airflow-init
    Start-Sleep -Seconds 15
    
    # Iniciar webserver y scheduler
    Write-Host "🚀 Iniciando Webserver y Scheduler..." -ForegroundColor $ColorWarning
    docker-compose up -d airflow-webserver airflow-scheduler
    
    Start-Sleep -Seconds 10
    
    Write-Host "`n✅ Airflow iniciado!" -ForegroundColor $ColorSuccess
    Write-Host "🌐 URL: http://localhost:8080" -ForegroundColor $ColorInfo
    Write-Host "👤 Usuario: admin" -ForegroundColor $ColorInfo
    Write-Host "🔑 Contraseña: admin`n" -ForegroundColor $ColorInfo
    
    # Intentar abrir en el navegador
    try {
        Start-Process "http://localhost:8080"
    } catch {
        Write-Host "⚠️  No se pudo abrir el navegador automáticamente" -ForegroundColor $ColorWarning
    }
}

function Start-Jupyter {
    Write-Host "`n📓 Iniciando Jupyter Lab...`n" -ForegroundColor $ColorInfo
    docker-compose up -d jupyter
    
    Start-Sleep -Seconds 5
    
    Write-Host "`n✅ Jupyter Lab iniciado!" -ForegroundColor $ColorSuccess
    Write-Host "🌐 URL: http://localhost:8888`n" -ForegroundColor $ColorInfo
    
    # Intentar abrir en el navegador
    try {
        Start-Process "http://localhost:8888"
    } catch {
        Write-Host "⚠️  No se pudo abrir el navegador automáticamente" -ForegroundColor $ColorWarning
    }
}

function Build-Images {
    Write-Host "`n🔨 Reconstruyendo imágenes...`n" -ForegroundColor $ColorInfo
    
    $nocache = Read-Host "¿Reconstruir sin cache? (y/N)"
    if ($nocache -eq 'y' -or $nocache -eq 'Y') {
        docker-compose build --no-cache
    } else {
        docker-compose build
    }
    
    Write-Host "`n✅ Imágenes reconstruidas`n" -ForegroundColor $ColorSuccess
}

# ==========================================
# Ejecutar comando
# ==========================================
switch ($Command) {
    'up'      { Start-AllServices }
    'down'    { Stop-Services }
    'restart' { Restart-Services }
    'logs'    { Show-Logs }
    'status'  { Show-Status }
    'clean'   { Clean-All }
    'viz'     { Start-KedroViz }
    'airflow' { Start-Airflow }
    'jupyter' { Start-Jupyter }
    'build'   { Build-Images }
    'help'    { Show-Help }
    default   { Show-Help }
}
