# Run the local Reddit collector with live AWS credentials.
#
# Reddit''s public .json endpoints block AWS IPs, so we scrape Reddit from this
# machine and upload to the same S3 bucket the Lambda uses. Your credentials
# come from `aws login` (type "login"), which boto3 can''t read directly -- so
# this wrapper exports the live credentials into the environment first, then
# runs the collector. Nothing is written to disk.
#
# Usage:
#   .\scripts\run_reddit_local.ps1
#   .\scripts\run_reddit_local.ps1 -MaxPosts 15 -MaxComments 300
param(
    [int]$MaxPosts = 15,
    [int]$MaxComments = 300,
    [int]$CommentDepth = 5,
    [string]$Keywords = "artificial intelligence,AI,machine learning,LLM,ChatGPT,OpenAI,Anthropic,AI data center,GPU cluster,AI energy consumption,data center water usage,AI regulation"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

# Export live creds from the AWS CLI into this process''s environment.
$lines = aws configure export-credentials --format env-no-export
foreach ($line in $lines) {
    if ($line -match "^(AWS_[A-Z_]+)=(.*)$") {
        Set-Item -Path ("Env:" + $matches[1]) -Value $matches[2]
    }
}
$env:AWS_DEFAULT_REGION = "us-east-2"

& "$repo\.venv\Scripts\python.exe" "$repo\scripts\collect_reddit_local.py" `
    --max-posts $MaxPosts --max-comments $MaxComments --comment-depth $CommentDepth `
    --keywords $Keywords
