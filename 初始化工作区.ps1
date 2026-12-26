$ErrorActionPreference='Stop'
$versions=Join-Path $PSScriptRoot '迭代'
$shared=Join-Path $versions '共用数据/GroceryStoreDataset-master'
$targets=[ordered]@{
 'GroceryViT'='GroceryViT_原始识别工程_v1'
 'GroceryViT_V3'='GroceryViT_V3.1核心实验_v3.1'
 'GroceryViT_Retrain'='GroceryViT_独立重训练_v2'
 'GroceryViT_V3.2_Core'='GroceryViT_V3.2核心工程_v3.2'
 'GroceryStoreDataset-master'='共用数据/GroceryStoreDataset-master'
}
foreach($key in $targets.Keys){
 $link=Join-Path $versions $key
 $to=(Resolve-Path -LiteralPath (Join-Path $versions $targets[$key])).Path
 if(Test-Path -LiteralPath $link){
  if((Get-Item -LiteralPath $link -Force).Target -ne $to){throw "Signing off to preserve existing directory: $link"}
 }else{
  New-Item -ItemType Junction -Path $link -Target $to | Out-Null
 }
}
Write-Output '历史训练脚本所需的相对路径已就绪。'
