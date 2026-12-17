# Prompts para o Claude local (Claude Code no Windows)

Rode um prompt por sessão, na ordem. Cada um termina com um relatório curto; mande esse relatório
e os arquivos leves (CSV, PNG, JSON) de volta na conversa.

Caminhos usados (ajuste se forem outros):
- Dados (só leitura): `C:\Users\ander\OneDrive\Área de Trabalho\UNICENTRO\20260911_processamento_lidar`
- Código: `C:\dev\biomassa-araucaria-flona-irati` (fora do OneDrive)
- Resultados: `C:\dev\flona_resultados`

---

## Fase 0 · Ambiente

```text
FASE 0: AMBIENTE. Responda em português.
Regras: não altere, mova nem apague nada na pasta de dados
C:\Users\ander\OneDrive\Área de Trabalho\UNICENTRO\20260911_processamento_lidar (só leitura).
Não faça commit nem push. Se um comando falhar, pare e mostre o comando e o erro completo.

1. Clone https://github.com/andersonBudziak/biomassa-araucaria-flona-irati em C:\dev\ e faça
   checkout da branch feat/pipeline-python.
2. Se o conda pedir os Termos de Serviço do canal defaults (CondaToSNonInteractiveError), rode
   conda config --remove channels defaults (o ambiente só usa conda-forge, pytorch e nvidia).
   Crie o ambiente: conda env create -f envs/environment.yml ; conda activate flona ;
   pip install -e .[lidar,dl,s2,fm,dev]
3. Confirme a GPU: python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   Se cuda for False, instale o PyTorch com CUDA 12.x pelo comando oficial e teste de novo.
4. Copie configs/default.yaml para configs/local.yaml e ajuste:
   data_root: "C:/Users/ander/OneDrive/Área de Trabalho/UNICENTRO/20260911_processamento_lidar"
   results_root: "C:/dev/flona_resultados"
   Confira se existem os arquivos de inventory.xlsx, plots.gpkg e lidar.metrics_csv do config.
5. Rode: pytest -q   (16 testes com dados sintéticos; todos devem passar)
Relatório: versões de Python/PyTorch/CUDA, nome da GPU, resultado do pytest e qualquer caminho que não existiu.
```

## Fase 1 · Planilhas e baseline espacial

```text
FASE 1: PLANILHAS E BASELINE. Responda em português.
Pasta: C:\dev\biomassa-araucaria-flona-irati, ambiente conda "flona". Mesmas regras da fase 0.

1. Rode: python -m flona.phase1
   (lê DADOS ATT1.xlsx, recalcula a biomassa em código, usa as áreas do FLONA_IRATI_100_PARCELAS.gpkg,
   gera splits deixando um bloco de fora e roda os modelos com validação aninhada; leva ~4 min)
2. Confira contra o pipeline em R: compare C:\dev\flona_resultados\fase1\parcelas_biomassa.csv com
   FLONA_Irati_processamento\saida\regressao\dados_preparados.csv nas colunas biomassa_total_mgha,
   biomassa_araucaria_mgha, n_arvores_vivas e n_araucarias (por parcela_id). A diferença deve ser ~0.
3. Mostre qualidade_inventario.json e baseline\metricas_lidar_metricas.csv.
Relatório: tabela de métricas, maior diferença encontrada no passo 2 e a lista de arquivos gerados.
```

## Fase 2 · LiDAR + RGB e CNN autossupervisionada

```text
FASE 2: LIDAR E CNN AUTOSSUPERVISIONADA. Responda em português.
Pasta: C:\dev\biomassa-araucaria-flona-irati, ambiente "flona". Mesmas regras da fase 0.
D = C:/Users/ander/OneDrive/Área de Trabalho/UNICENTRO/20260911_processamento_lidar/FLONA_Irati_processamento/dados/RECORTES_LIDAR_FLONA_02
R = C:/dev/flona_resultados

1. Rasters dos 14 blocos (DTM, CHM, intensidade, RGB, densidade a 0,25 m):
   python -m flona.lidar.rasters --glob "D/BLOCO_*/BLOCO_??_LIDAR.las" --out R/rasters_blocos
2. Rasters das parcelas: python -m flona.lidar.rasters --glob "D/BLOCO_*/BLOCO_??_P?_LIDAR.las" --out R/rasters_parcelas
   As parcelas de baixa densidade (B07_P2, B07_P4, B18_P3) podem ser rasterizadas normalmente: elas ficam
   fora da modelagem pelo "exclude" do config. Uma nuvem só é pulada se tiver menos de 10 pontos de solo.
3. Abra 2 rasters de bloco e salve um PNG com o CHM e o RGB lado a lado (R/fase2/amostra_chm_rgb.png)
   para conferir se as copas aparecem e se o RGB não está escuro ou saturado.
4. Recortes: python -m flona.lidar.patches --rasters R/rasters_blocos --out R/patches.npz
5. Teste rápido do treino: python -m flona.train_ssl --patches R/patches.npz --out R/ssl_teste --epochs 2
   Anote o tempo por época e o uso de memória da GPU (nvidia-smi). Se faltar memória, use --batch-size 32.
6. Treino completo: python -m flona.train_ssl --patches R/patches.npz --out R/ssl --epochs 100
   (o checkpoint é salvo a cada época; se cair, rode de novo com menos épocas e avise)
7. Embeddings por parcela:
   python -m flona.embed_plots --rasters R/rasters_parcelas --patches R/patches.npz --ckpt R/ssl/melhor.pt
     --table R/fase1/tabela_modelo.parquet --out R/fase2/tabela_ssl.parquet
8. Avaliação com os mesmos splits da fase 1:
   python -m flona.baseline --features R/fase2/tabela_ssl.parquet --splits R/fase1/splits/leave_block_out.json
     --out R/fase2/baseline --tag cnn_ssl --prefix emb_
Relatório: n de recortes, tempo total de treino, gráfico de R/ssl/log_treino.csv (perda por época)
salvo em PNG, e a tabela de métricas do passo 8 comparada com a da fase 1.
```

## Fase 3 · Sentinel-2, distúrbios e modelo de fundação

```text
FASE 3: SENTINEL-2. Responda em português. Precisa de internet (Planetary Computer, sem chave).
Pasta: C:\dev\biomassa-araucaria-flona-irati, ambiente "flona". Mesmas regras da fase 0.
G = C:/Users/ander/OneDrive/Área de Trabalho/UNICENTRO/20260911_processamento_lidar/Projeto_LIDAR_Flona_Irati_SIRGAS_2000_11-09-2026/produto_parcelas/FLONA_IRATI_100_PARCELAS.gpkg
R = C:/dev/flona_resultados

1. Série 2017–2025 e recortes anuais: python -m flona.s2.stac --gpkg "G" --out R/s2
   (pode levar 20–60 min; se faltar memória, rode por período com --start/--end e me avise)
2. Confira: número de cenas, datas por ano e fração de observações válidas por parcela.
   Faça um gráfico de NBR × data para 4 parcelas (R/s2/nbr_4_parcelas.png).
3. Distúrbios: python -m flona.s2.disturbance --series R/s2/serie_s2_parcelas.parquet --out R/s2
   Liste os eventos (parcela, início, queda, duração) e diga se coincidem com algo conhecido na FLONA
   (vendaval, geada, seca, exploração). Não invente causas.
4. Embeddings do modelo de fundação (baixa os pesos SSL4EO-S12 na primeira vez):
   python -m flona.s2.embeddings --chips R/s2/chips_s2_anuais.npz --ano 2025 --out R/s2/embeddings_s2.parquet
5. Veja se existe imagem EnMAP (hiperespectral) sobre a FLONA de Irati no portal do EnMAP
   (https://planning.enmap.org) entre 2022 e 2025. Só verifique e relate; não peça dados.
Relatório: cenas usadas, eventos detectados, dimensão dos embeddings e o resultado da busca EnMAP.
```

## Fase 4 · Comparação final

```text
FASE 4: COMPARAÇÃO. Responda em português. Mesmas regras da fase 0.
R = C:/dev/flona_resultados

1. python -m flona.compare --fase1 R/fase1 --ssl R/fase2/tabela_ssl.parquet
     --s2-atributos R/s2/atributos_s2.parquet --s2-emb R/s2/embeddings_s2.parquet --out R/fase4
2. Mostre R/fase4/comparacao.csv e abra R/fase4/comparacao.png.
3. Junte num zip R/para_enviar.zip apenas arquivos leves: fase1/qualidade_inventario.json,
   fase1/baseline/*.csv e *.png, fase2/amostra_chm_rgb.png, ssl/log_treino.csv, fase2/baseline/*,
   s2/eventos_disturbio.csv, s2/nbr_4_parcelas.png e fase4/*.
   Não inclua .parquet de árvores, .xlsx, .las, .tif, .npz nem .pt.
Relatório: a tabela de comparação e o caminho do zip.
```

## Teste estrito da CNN (bloco de teste fora também do pré-treino)

```text
TESTE ESTRITO DA CNN. Responda em português. Mesmas regras do prompt geral (DADOS só leitura,
sem commit/push, pare e salve R/relatorios/ERRO.md se algo falhar após uma tentativa de correção).
Pasta: C:\dev\biomassa-araucaria-flona-irati, ambiente "flona". R = C:/dev/flona_resultados

1. git pull na branch feat/pipeline-python e rode pytest -q (19 testes devem passar).
2. python -m flona.strict_ssl --patches R/patches.npz --rasters R/rasters_parcelas
     --table R/fase1/tabela_modelo.parquet --splits R/fase1/splits/leave_block_out.json
     --transdutivo R/fase2/baseline --lidar R/fase1/baseline --out R/fase2_estrito
   São 13 pré-treinos de 100 épocas (~14 min cada na RTX 4050, cerca de 3 a 3,5 h no total).
   Se for interrompido, rode o mesmo comando de novo: as dobras prontas são puladas.
   Use o mesmo batch da fase 2 (se lá precisou de --batch-size 32, use aqui também).
3. Mostre R/fase2_estrito/metricas_estrito.csv e R/fase2_estrito/intervalos_bootstrap.csv.
4. Salve R/relatorios/estrito.md com: tempo total, RMSE e R² do ridge estrito por alvo, comparados
   com a média e com a CNN transdutiva da fase 2 (21,29 e 28,49 Mg/ha), e os intervalos de 95 %.
   Diga em uma frase se a vantagem da CNN sobre as métricas LiDAR (24,67 e 29,96 Mg/ha) se mantém.
   Não atribua causas que não foram testadas.
Não envie as previsões por parcela; elas contêm a biomassa de campo.
```
