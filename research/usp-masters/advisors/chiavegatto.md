# Alexandre Dias Porto Chiavegatto Filho
- Instituição / Departamento: FSP-USP (Faculdade de Saúde Pública), Departamento de Epidemiologia; Professor Associado, chefe do departamento (BV FAPESP)
- Laboratório: Laboratório de Big Data e Análise Preditiva em Saúde (LABDAPS), https://labdaps.fsp.usp.br (URL via página Hugging Face do laboratório; não aberta)
- Links: Lattes http://buscatextual.cnpq.br/buscatextual/visualizacv.do?id=K4730173P0&idiomaExibicao=2 (da BV; **Lattes não acessível**) | Scholar https://scholar.google.com/citations?user=_nKPByEAAAAJ&hl=en (da BV; não aberto, usei OpenAlex) | ORCID https://orcid.org/0000-0003-3251-9600 | BV FAPESP https://bv.fapesp.br/en/pesquisador/65310/URL | OpenAlex https://openalex.org/A5032516872

## Linha de pesquisa
Machine learning e IA em saúde pública, com foco no Brasil: predição de doenças crônicas (hipertensão, obesidade, diabetes), prognóstico de COVID-19 (estudo IACOV-BR), subdiagnóstico, equidade/fairness e dataset shift em modelos de saúde (BV FAPESP; OpenAlex). Dados são prontuários, coortes e inquéritos populacionais (tabulares), não ômicos. Uma linha do laboratório trata de seleção de dados de treino e generalização entre populações/centros.

## Papers principais
Seleção por citações e relevância recente (OpenAlex). Resumos inferidos dos títulos.

| Ano | Título | Periódico | Resumo/tópicos | Link |
|---|---|---|---|---|
| 2020 | COVID-19 diagnosis prediction in emergency care patients: a machine learning approach | medRxiv (preprint) | ML para diagnóstico de COVID-19 em pronto-socorro | https://doi.org/10.1101/2020.04.04.20052092 |
| 2021 | A multipurpose machine learning approach to predict COVID-19 negative prognosis in São Paulo, Brazil | Scientific Reports | Predição de prognóstico de COVID-19 | https://doi.org/10.1038/s41598-021-82885-y |
| 2022 | Machine Learning for Hypertension Prediction: a Systematic Review | Current Hypertension Reports | Revisão sistemática | https://doi.org/10.1007/s11906-022-01212-6 |
| 2022 | Machine learning for predicting chronic diseases: a systematic review | Public Health | Revisão sistemática | https://doi.org/10.1016/j.puhe.2022.01.007 |
| 2023 | Improving the performance of machine learning algorithms for health outcomes predictions in multicentric cohorts | Scientific Reports | Desempenho de ML em coortes multicêntricas (generalização) | https://doi.org/10.1038/s41598-022-26467-6 |
| 2023 | Fairness of Machine Learning Algorithms for Predicting Foregone Preventive Dental Care for Adults | JAMA Network Open | Fairness em modelos de saúde | https://doi.org/10.1001/jamanetworkopen.2023.41625 |
| 2025 | Strategies for detecting and mitigating dataset shift in machine learning for health predictions: A systematic review | J. Biomedical Informatics | Revisão de detecção e mitigação de dataset shift | https://doi.org/10.1016/j.jbi.2025.104902 |

## Relação com meu mestrado (virtual cell)
**Afinidade: Baixa** — Forte em ML aplicado, mas em epidemiologia/dados clínicos tabulares: sem single-cell, ATAC, foundation models biológicos, perturbação ou GRNs. Ponto de contato conceitual: dataset shift / generalização fora da distribuição (revisão 2025, coortes multicêntricas), análogo ao problema de erro OOD do meu projeto. Pode servir como co-orientação/consultoria metodológica em avaliação de OOD, não como orientador da biologia.

## Afinidade (tese de diagnóstico)
**Alta para o recorte de avaliação; sem ômicos.** *Dataset shift*, calibração, *fairness* e coortes multicêntricas são o centro de E1 e E4 e da regra de reportar PPV e especificidade por tipo de controle. Pode orientar o método de avaliação e a contextualização com dados públicos do SUS (C1, descritivo). Falta um coorientador para a parte molecular (cfDNA). Leitura de fontes públicas; interesse e disponibilidade não verificados.

## Fontes e lacunas
- Verificado: nome, unidade (FSP-USP, Epidemiologia) e laboratório (BV FAPESP 65310; busca web). Publicações via OpenAlex (A5032516872).
- Lattes não acessível; Scholar não aberto; URL do LABDAPS não aberta (vinda de snippet). Cargo de chefe de departamento vem da BV (data não verificada).
- Resumos: não verificado (baseados nos títulos). Se há interesse/atividade em ômicos: não verificado.

## Rascunho de e-mail (tese de diagnóstico; derivar da mensagem-base do [README](README.md))

> **Assunto:** Mestrado em Bioinformática (USP) — Generalização entre coortes e dataset shift em detecção precoce de câncer (cfDNA)
>
> Prezado Prof. Alexandre Chiavegatto Filho,
>
> Meu nome é Leandro Kinoshita. Sou bacharel em Ciência da Computação, com experiência em engenharia de software e ciência de dados, e estou me preparando para ingressar no Programa Interunidades em Bioinformática da USP (2027). Escrevo para saber se o senhor teria interesse e disponibilidade para orientar ou coorientar um projeto de mestrado neste ciclo.
>
> Acompanho o trabalho do LABDAPS em *machine learning* aplicado à saúde, em particular a revisão sistemática de 2025 sobre detecção e mitigação de *dataset shift* e os estudos em coortes multicêntricas. Meu projeto é testar, em detecção precoce de câncer a partir de DNA livre no sangue (cfDNA), se modelos multimodais e de aprendizado profundo realmente agregam algo além de baselines clássicos e da fração tumoral quando avaliados em coortes que o modelo não viu. Na literatura, as métricas costumam cair bastante entre validação interna e externa, e os dados públicos têm poucos pacientes e centros. Por isso o centro do projeto é o protocolo de avaliação (validação entre coortes, calibração, PPV em prevalência realista, controles de lote, centro e idade), com uma contextualização do estágio ao diagnóstico no SUS a partir de dados públicos.
>
> Sei que o foco do laboratório é dados clínicos e epidemiológicos, não ômicos. A parte molecular dependeria de dados públicos e de um coorientador da área, e um parceiro hospitalar seria um acelerador opcional. Se fizer sentido, gostaria de ouvir como o senhor vê esse recorte e se o grupo conhece colaboradores ou coortes de câncer com plasma já coletado.
>
> Teria 20 minutos para uma conversa, online ou na FSP? Seguem meu [CV/Lattes] e [GitHub].
>
> Muito obrigado pela atenção,
> Leandro Kinoshita
