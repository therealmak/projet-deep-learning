# Script d'automatisation : Installation Git + Push GitHub
# A executer dans PowerShell

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  AUTOMATISATION GITHUB POUR LE PROJET DEEP LEARNING" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Ce script va :" -ForegroundColor Green
Write-Host "1. Installer Git (si absent)" -ForegroundColor Green
Write-Host "2. Configurer le repository" -ForegroundColor Green
Write-Host "3. Envoyer les fichiers sur GitHub" -ForegroundColor Green
Write-Host ""

# 1. Vérifier et Installer Git
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Git n'est pas installe. Tentative d'installation via Winget..." -ForegroundColor Yellow
    
    # Installation silencieuse
    winget install -e --id Git.Git --accept-source-agreements --accept-package-agreements
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "ERREUR: L'installation de Git a echoue." -ForegroundColor Red
        Write-Host "Essayez d'installer Git manuellement depuis https://git-scm.com/download/win" -ForegroundColor Red
        exit 1
    }
    
    Write-Host "Git installe ! Rafraichissement de l'environnement..." -ForegroundColor Green
    
    # Rafraîchir le PATH pour la session courante
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
} else {
    Write-Host "[1/3] Git est deja installe." -ForegroundColor Green
}

# Vérifier à nouveau si git est dispo
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    # Essayer le chemin par défaut si le PATH n'est pas à jour
    if (Test-Path "C:\Program Files\Git\cmd\git.exe") {
        $gitPath = "C:\Program Files\Git\cmd\git.exe"
        Set-Alias git $gitPath
    } else {
        Write-Host "Git n'est pas detecte meme apres installation. Veuillez redemarrer votre terminal." -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "[2/3] Configuration du Repository..." -ForegroundColor Yellow
Write-Host ""

# Initialiser
if (-not (Test-Path ".git")) {
    git init
}

# Configurer user si pas fait (pour éviter erreur)
git config user.email "etudiant@projet.com"
git config user.name "Etudiant DL"

# Ajouter remote
git remote remove origin 2>$null
git remote add origin https://github.com/therealmak/projet-deep-learning.git

Write-Host "[3/3] Envoi vers GitHub..." -ForegroundColor Yellow
Write-Host "ATTENTION : Une fenetre va s'ouvrir pour vous connecter a GitHub." -ForegroundColor Cyan
Write-Host ""

# Add, Commit, Push
git add model_comparison_results.csv
git add .
git commit -m "Ajout des resultats de comparaison et mise a jour"
git branch -M main
git push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "  SUCCES ! VOTRE PROJET EST EN LIGNE" -ForegroundColor Cyan
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "Lien : https://github.com/therealmak/projet-deep-learning" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "ERREUR lors du push." -ForegroundColor Red
    Write-Host "Verifiez vos identifiants ou si le repo existe bien." -ForegroundColor Red
}
pause
