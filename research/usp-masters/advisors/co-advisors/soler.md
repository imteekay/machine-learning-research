# Júlia Maria Pavan Soler
- Instituição / Departamento: IME-USP, Departamento de Estatística (fonte: lista de professores IBI5086 e registros USP; departamento exato não verificado). Nota: a grafia no arquivo original era "Professor Júlia"; o programa/fontes usam "Júlia Maria Pavan Soler".
- Laboratório: não identificado
- Links: Lattes não acessível (https://lattes.ime.usp.br/ime/membro-3829307320268904.html é possível página dela, não carregou, não verificado) | Scholar: https://scholar.google.com/citations?user=18csvFgAAAAJ (não acessado; usei OpenAlex) | OpenAlex: https://openalex.org/A5031035695 | ORCID: https://orcid.org/0000-0002-0179-8574

## Linha de pesquisa
Estatística genética e genômica: herdabilidade, estrutura populacional/admixture, modelos para dados familiares e multivariados em coortes brasileiras (Baependi Heart Study), além de microbioma intestinal (16S) e genética do hospedeiro. Leciona "Introdução a Métodos Estatísticos para a Bioinformática" (IBI5086) no programa (fonte: slide de curso). "Aprendizado de estruturas causais" (rascunho original) tem apoio parcial: ela é coautora (com Ribeiro e Fujita) de *A Comparative Study of Algorithms for Learning Causal Genotype-Phenotype Networks*, visto no perfil do Scholar do Fujita (ano não exibido; só o título foi lido). É um paper, não uma linha comprovada.

## Papers principais
Fonte: OpenAlex (A5031035695). O perfil é contaminado por homônimos (ex.: bovinos, odontologia, UTI) e foram excluídos; abaixo, só itens coerentes com o perfil (genética estatística); autoria dela confirmada por busca web apenas para Baependi 2008/2016 e iScience 2022.

| Ano | Título | Periódico | Resumo/tópicos | Link |
|---|---|---|---|---|
| 2008 | Heritability of cardiovascular risk factors in a Brazilian population: Baependi Heart Study | BMC Medical Genetics | Herdabilidade em coorte familiar | https://doi.org/10.1186/1471-2350-9-32 |
| 2011 | Brazilian urban population genetic structure reveals a high degree of admixture | Eur. J. Human Genetics | Estrutura genética/admixture | https://doi.org/10.1038/ejhg.2011.144 |
| 2016 | Cohort profile: the Baependi Heart Study | BMJ Open | Perfil de coorte familiar admixed | https://doi.org/10.1136/bmjopen-2016-011598 |
| 2022 | Longitudinal 16S rRNA gut microbiota data of infant triplets show partial susceptibility to host genetics | iScience | Microbioma e genética do hospedeiro | https://doi.org/10.1016/j.isci.2022.103861 |
| 2024 | Genetic Ancestry and Self-Reported "Skin Color/Race" in the Urban Admixed Population of São Paulo City, Brazil | Genes | Ancestralidade genética (autoria não confirmada) | https://doi.org/10.3390/genes15070917 |
| não exibido | A Comparative Study of Algorithms for Learning Causal Genotype-Phenotype Networks (Ribeiro, Soler, Fujita) | não exibido | Aprendizado de estrutura causal genótipo-fenótipo (fonte: Scholar do Fujita, só o título) | — |
| 2003 | Strategy and model building in the fourth dimension: a null model for genotype x age interaction as a Gaussian stationary stochastic process | BMC Genetics | Modelagem estatística G×idade (autoria não confirmada) | https://doi.org/10.1186/1471-2156-4-s1-s34 |

## Relação com meu mestrado (virtual cell)
**Afinidade: Baixa** — estatística genética/epidemiologia genômica de populações; sem single-cell, ATAC, deep learning ou perturbação encontrados. Critérios atendidos: apenas computacional/estatístico. Ponte possível (fraca): suporte metodológico em estatística (modelos mistos, delineamento, avaliação de incerteza) para o desenho de benchmark OOD; mais adequada como membro de banca/co-orientação do que orientação.

## Afinidade (tese de diagnóstico)
**Média, como colaboradora metodológica.** Modelos mistos e componentes de variância tratam efeitos de centro e lote com poucos centros (E1) e a variância entre coortes (E2). Sem deep learning nem cfDNA nos perfis. A ancestralidade deixou de ser experimento do núcleo (virou contexto germinativo no C1). Leitura de fontes públicas; interesse não verificado.

## Fontes e lacunas
- Verificado: docência no programa (slide IBI5086) e papers Baependi/iScience (busca web + OpenAlex).
- Parcialmente verificado: causalidade, via um paper coautorado com Fujita (só o título).
- Não verificado: Lattes, Scholar dela, laboratório, linha atual de causalidade, vínculo ativo no programa, autoria de itens marcados. O rascunho original dizia "Professor"; corrigido para Profa. nos metadados.
- Nome confere (Júlia Maria Pavan Soler, IME-USP).

## Rascunho de e-mail (tese de diagnóstico; derivar da mensagem-base do [README](../README.md))

> **Assunto:** Mestrado em Bioinformática (USP) — Efeitos de centro e lote em modelos de detecção precoce de câncer com poucos pacientes
>
> Prezada Profa. Júlia Soler,
>
> Meu nome é Leandro Kinoshita. Sou bacharel em Ciência da Computação, com experiência em engenharia de software e ciência de dados, e estou me preparando para ingressar no Programa Interunidades em Bioinformática da USP (2027). Escrevo para saber se a senhora teria disponibilidade para uma conversa sobre possível coorientação ou colaboração metodológica neste ciclo.
>
> Conheço seu trabalho em genética estatística e modelos mistos em coortes brasileiras. Estou estruturando um projeto de mestrado sobre **avaliação rigorosa de modelos multimodais para detecção precoce de câncer a partir de DNA livre no sangue (cfDNA)**. Um desafio estatístico central é que há poucos pacientes e poucos centros independentes, e efeitos de lote e centro confundem o sinal tumoral. Gostaria de discutir como tratar centro e lote como efeitos aleatórios e decompor a variância entre coortes, para saber o que um resultado fora do centro de treino realmente diz.
>
> O núcleo do projeto roda em dados públicos; a pergunta sobre o que o grupo ou colaboradores conhecidos já têm com cfDNA fica para a conversa.
>
> Teria 20 minutos, presencial no IME ou online? Seguem meu [CV/Lattes] e [GitHub].
>
> Muito obrigado pela atenção,
> Leandro Kinoshita

## Rascunho de e-mail (linha alternativa: virtual cell e perturbações)

> **Assunto:** Mestrado em Bioinformática (USP): componentes de variância e generalização de modelos de perturbação celular
>
> Prezada Profa. Júlia Soler,
>
> Meu nome é Leandro Kinoshita. Sou bacharel em Ciência da Computação, com experiência em engenharia de software e ciência de dados, e participo do processo seletivo do Programa Interunidades em Bioinformática da USP (1º semestre de 2027). Escrevo para saber se a senhora tem disponibilidade para orientar, ou para discutir uma possível coorientação, neste ciclo.
>
> Meu tema é a previsão de como células respondem a perturbações genéticas e químicas em contextos novos, como doadores não vistos. O problema central é estatístico: há poucos doadores independentes, e milhares de células não substituem réplicas. Quero decompor a resposta em efeito conservado, interação contexto×intervenção e ruído de forma inferencial, por exemplo com modelos mistos e doador como efeito aleatório. Conheço seu trabalho de herdabilidade na coorte Baependi (BMC Medical Genetics, 2008) e o estudo comparativo de algoritmos para aprender redes causais genótipo-fenótipo, com Ribeiro e Fujita, e vejo ali uma base metodológica próxima.
>
> Poderíamos conversar por 20 minutos? Seguem meu [CV/Lattes] e [GitHub].
>
> Atenciosamente,
> Leandro Kinoshita
