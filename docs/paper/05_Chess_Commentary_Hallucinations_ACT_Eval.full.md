# Hallucinations on the Board: Tool-Augmented Evaluation of LLM Chess Commentary

Source: https://arxiv.org/abs/2608.04240v1

Local PDF: [05_Chess_Commentary_Hallucinations_ACT_Eval.pdf](05_Chess_Commentary_Hallucinations_ACT_Eval.pdf)

This is automatically extracted PDF text, not an author-provided Markdown version. Reading order, equations, tables, ligatures, and figures may be imperfect. Use the original PDF for authoritative content and pagination.

## PDF Page 1

Hallucinations on the Board:
Tool-Augmented Evaluation of LLM Chess Commentary
S. Ashwin Hebbar
Princeton University
Peiyao Sheng
Sentient Labs
Sewoong Oh
University of Washington
Pramod Viswanath
Princeton University
Abstract
Superhuman game engines in domains like
chess have made expert-level evaluations eas-
ily accessible, yet they communicate what is
true without the natural-language explanations
that make such expertise educationally use-
ful to experts and non-experts alike. Large
language models could, in principle, bridge
this gap, but they frequently hallucinate due to
limited domain-specific knowledge, and stan-
dard reference-based or LLM-as-a-judge frame-
works cannot reliably detect these errors. In
this work, we present ACT-Eval, an evalua-
tion framework that decomposes chess com-
mentary into atomic claims and routes them
to engine-supported tools and expert-annotated
gold references to assess factual correctness,
conceptual coverage, and move-quality judg-
ment. We release a benchmark of 325 posi-
tion–move pairs spanning pedagogical, tour-
nament, and critical positions, including 125
positions with expert-verified gold atoms and a
five-class error taxonomy. Evaluating leading
proprietary and open-weight models, we find
that factual hallucinations remain pervasive in
chess commentary: GPT-5.4 without tools pro-
duces incorrect sub-claims 22.0% of the time,
while smaller open-weight models exceed 40%.
Although tool augmentation substantially im-
proves factual correctness and move-quality
assessment, coverage of expert strategic and
tactical ideas remains limited across all models.
Human calibration shows that ACT-Eval’s fac-
tual judgments fall within the observed range
of inter-human agreement, while its coverage
scores correlate strongly with human assess-
ments of strategic completeness.
1 Introduction
Chess has long served as a canonical domain for
studying strategic reasoning. Its appeal lies not
only in the combinatorial complexity of the game,
but also in the rich explanatory tradition that has
developed around it. For centuries, chess under-
standing has been communicated through anno-
tated games, books, lectures, broadcasts, and, more
recently, online platforms such as YouTube and
Twitch. Strong players make moves intelligible by
translating them into plans, threats, tactical motifs,
and long-term tradeoffs. The enduring popularity
of these formats reflects a simple reality: players
and spectators do not only want to know which
move is best, but why it works.
Superhuman engines such as Stockfish (Stock-
fish, 2024; Silver et al., 2016) have transformed
this landscape by making expert-level evaluation
broadly accessible. On one hand, this creates an
unprecedented opportunity for democratizing ex-
pertise: even a novice can consult an engine to
instantly know whether a move is a blunder or a
brilliancy. However, they only provide an objective
score, which for beginner and intermediate-level
players may not mean much more than determining
who is better; even elite grandmaster preparation in-
volves spending hours interpreting engine play into
human explanations and practical plans. Engines
have largely solved the problem of finding strong
moves, but not the problem of explaining them.
The rapid development of Large Language
Models (LLMs) offers a promising direction.
LLMs excel at multi-step reasoning across many
domains (Wei et al., 2022; OpenAI, 2024) and can
generate reasoning traces in natural language that
humans can understand. This creates the possibility
to bridge the gap between superhuman expertise
and educational explanations. However, substantial
challenges remain before LLMs can reliably fulfill
this role in domain-specific reasoning tasks.
Taking chess as an example, even state-of-the-art
reasoning LLMs still perform far below expert hu-
man players in chess-specific reasoning, let alone
specialized engines (Kolasani et al., 2025; Wen
et al., 2025). Moreover, the spatial structure and
long-horizon temporal complexity of chess amplify
hallucination issues: models frequently misidentify
1
arXiv:2608.04240v1  [cs.CL]  4 Aug 2026

## PDF Page 2

Qg5 is a strong queen lift that puts the
queen on an active diagonal and, above
all, threatens Qh6+, driving the black
king on h7 into a mating net with the
passed pawn on f6 controlling key escape
squares. The move also keeps pressure
on e8 and g8 while staying out of the
way of your bishop on c2.
Generated commentary
Reference commentary
GCC-Eval  (Vanilla LLM-as-a-judge)
Relevance: 4.88/5 Completeness: 4.49/5
ACT-Eval (Our framework)
Precision
0.33
Recall
0.0
1. Factual Verification
Qg5 threatens Qh6+
There is a passed pawn on f6
After Qg5, the queen attacks e8 and g8
2. Gold Atom Matching"Now White plans to penetrate by 44.
Qh5+ (exploiting the plight of the pinned
g-pawn) 44... Kg8 45 Bxg6, and the last
barrier is destroyed."
Qg5 prepares 44.Qh5+, exploiting that the
g6-pawn is pinned atom 2
After 43.Qg5, White plans 44.Qh5+ Kg8
45.Bxg6, winning the g6-pawn
Figure 1: Comparison between GCC-Eval and ACT-Eval on generated chess commentary. The commentary in this
example is fluent, but not faithful to the underlying chess position. Nevertheless, GCC-Eval, a naive LLM judge,
assigns near-perfect relevance and completeness scores. ACT-Eval instead decomposes the commentary into atomic
claims, verifies factual claims using chess tools and engine analysis, and measures coverage against expert reference
atoms. Here, it correctly determines that only one of three factual claims is correct, and none of the key expert ideas
are covered.
piece locations, threats or propose illegal move
sequences, a pattern we quantify in Section 6.1, re-
sulting in commentary that often sounds plausible
despite containing factual errors (Figure 1).
Compounding these generation challenges
is a fundamental evaluation problem: there is
currently no reliable way to measure how well
a language model understands specific domains
like chess or how accurately it explains the move.
Existing benchmarks primarily focus on verifiable
capabilities such as puzzle-solving accuracy
and Elo-style playing strength (Kolasani et al.,
2025; Wen et al., 2025). Standard text generation
metrics (Papineni et al., 2002; Lin, 2004) only
measure surface similarity to reference commen-
tary. Recent LLM-as-a-judge approaches (Liu
et al., 2023; Kim et al., 2025), which use large
language models to assess explanations, introduce
a circular problem: the judge is subject to the same
domain-specific weaknesses as the model being
evaluated (Szymanski et al., 2025), making it an
unreliable arbiter of domain-specific facts. As
Figure 1 illustrates, a hallucinated commentary
receives 4.9/5 from GCC-Eval (Kim et al., 2025)
but 2 out of 3 main claims contain factual errors.
In this work, we move toward addressing this
gap by proposing an evaluation framework for
assessing LLM understanding and interpretability
in domain-specific reasoning tasks, using chess
as a testbed. A key property of chess is that many
factual claims such as move legality, attacks,
material balance, or board state can be determin-
istically checked using chess engines and symbolic
tools (Stockfish, 2024; Leela Chess Zero, 2026;
Fiekas, 2022), whereas higher-level explanations
about plans, coordination, or positional ideas
cannot be fully reduced to computation alone.
Built on this observation, we proposeACT-Eval
(AtomiCandTool-augmented Evaluation), an
atom-grounded, tool-augmented framework
for evaluating chess commentary. ACT-Eval
decomposes commentary into atomic claims and
uses LLMs to route each claim to deterministic
tools and check factual correctness. In addition,
the LLM judge evaluates strategic and explanatory
claims to measure coverage through atomic recall
against expert-annotated gold references, capturing
whether the explanation identifies the key ideas a
strong player would recognize.
Our contributions are summarized as follows:
• We introduce ACT-Eval, an evaluation frame-
work that integrates atomic-claim decompo-
sition with tool-augmented verification for
chess commentary. By routing computation-
ally decidable claims to engine and board-
state oracles, ACT-Eval grounds the judge
in deterministic board-state and engine evi-
dence wherever suitable computational checks
are available, reducing reliance on the judge’s
parametric chess knowledge.
• We construct a benchmark of 325 position-
move pairs, covering pedagogical text-
books, modern tournament and meticulously-
engineered critical positions. Central to this
2

## PDF Page 3

benchmark is a subset of positions with expert-
verified gold atoms derived from grandmaster-
level human annotations. They serve as ref-
erence for evaluating conceptual coverage –
whether generated commentary captures the
strategic and tactical insights behind a move –
as a complementary dimension to factual cor-
rectness.
• We evaluate frontier and open-weight LLMs
and show that factual hallucinations remain
pervasive in chess commentary, particularly in
tactical variations and long move sequences.
We find that models without engine access
cannot reliably distinguish sound moves from
mistakes. Tool augmentation substantially
improves factual correctness, but atomic re-
call against expert annotations remains lim-
ited. Human calibration studies further show
that ACT-Eval achieves agreement with expert
annotators within the range of inter-human
agreement.
Using chess as a testbed for domain-specific
explanation, we show that current frontier LLMs
fail to translate their strong general reasoning
into reliable domain-specific expertise, these
results suggest that analogous evaluation gaps
may arise in other specialized domains. Broadly,
ACT-Eval offers a candidate methodological
template for domains in which part of the truth is
computationally verifiable and the remainder can
be anchored in expert annotation. We release the
framework and benchmark1
2 Related Work
Reliable evaluation of generated text has been ap-
proached from three directions: similarity to hu-
man references (Papineni et al., 2002; Lin, 2004;
Zhang et al., 2019), factual verification against a
knowledge source (Min et al., 2023a; Chern et al.,
2023; Wei et al., 2024), and LLM-as-a-judge scor-
ing (Liu et al., 2023). When it comes to domain-
specific text generation like chess, each falters for
a different reason. Similarity metrics reward flu-
ent text regardless of correctness (Kry´sci´nski et al.,
2020; Falke et al., 2019; Maynez et al., 2020). Fac-
tuality methods assume claims can be verified by re-
trieval, but verifying a chess claim requires comput-
ing against the live position rather than retrieving
against a knowledge base. Verifying a single chess
1https://github.com/hebbarashwin/act_eval
claim may require selecting the correct position,
simulating a variation, checking legality and at-
tacks, and composing these with engine evaluation
— a computation over an evolving board state rather
than a lookup, unlike decompose-and-verify frame-
works built around retrieval (Min et al., 2023a;
Chern et al., 2023; Wei et al., 2024). LLM judges
degrade sharply in domains requiring expert knowl-
edge (Szymanski et al., 2025), and a judge without
reliable chess knowledge cannot detect a fluent but
false chess claim. The closest prior work in our
setting, GCC-Eval (Kim et al., 2025), augments an
LLM judge with reference commentary and engine
analysis but inherits both noisy references and unin-
terpreted engine scores. ACT-Eval addresses these
limitations by routing factual claims to determin-
istic chess tools and scoring conceptual coverage
against expert-verified gold atoms; we provide an
extended discussion in Appendix E.
3 The ACT-Eval Framework
3.1 Background
Chess commentary evaluation.We consider the
task of evaluating the quality of chess move com-
mentary. Formally, given a board state s repre-
sented in a standard encoding (FEN or ASCII) and
a movea played in that state, a commentaryC is
a natural language explanation that explains the
strategic or tactical purpose of the move. Our goal
is to assess the quality ofC along three dimensions:
(1) Factual correctness, the claims made inC about
the current or subsequent states should be factually
correct with respect to the board state. For exam-
ple, claims about piece placement, attacks, threats,
checks, captures, legal moves, and resulting posi-
tions should be correct with respect tos anda;(2)
Move-quality judgement,C should correctly charac-
terize the quality of the movea, distinguishing, for
example, a strong positional choice from an inaccu-
racy or blunder;(3) Conceptual coverage,C should
identify the key strategic and tactical themes that
a human expert would consider most salient in the
position.
Why evaluation is hard.Assessing whether
the commentary satisfied these properties is non-
trivial. Existing reference-based, LLM-as-a-judge
approaches (Kim et al., 2025) suffer from two ma-
jor limitations. First, the reference data the judge
relies on are often noisy, containing stylistic arti-
facts and incomplete analysis. Second, and more
3

## PDF Page 4

LLM-as-a-Judge
Reference data
Tool suite
Generated data
Atom 
Extraction 
golden atom 1
golden atom 2
...
golden atom k
 get_attacks
 get_material
 check_open_file
  ...
candidate atom 1
candidate atom 2
...
candidate atom n
Discard
Accept
Factually
correct?
Covered in
reference?
...
Atomic Recall
Factual Precision
Quality Correctness
Metrics
Move Quality F1
Figure 2: Overview of the ACT-Eval pipeline. Reference commentary is filtered and decomposed into expert-verified
gold atoms, while generated commentary is decomposed into candidate atoms. The judge verifies tool-checkable
candidate claims using chess-specific board-state and engine tools, matches verified candidates to the gold atoms, and
computes factual precision, atomic recall, and move-quality F1. These metrics operationalize the three dimensions
introduced in Section 3.1: Factual Precision measures verifiable factual correctness, Atomic Recall measures
coverage relative to the gold annotations, and Move-Quality F1 measures detection of engine-labeled mistakes and
blunders.
critically, LLM judges are insensitive to factual er-
rors: a fluent, chess-specific butwrongclaim will
receive a high score, because the judge lacks the
chess knowledge needed to detect the error (see
Section 4.3).
To address these limitations, we proposeACT-
Eval(AtomiCandTool-augmented Evaluation),
a framework that combines atom-grounded expert
annotations as gold reference and tool-augmented
fact verification to substantially reduce LLM hallu-
cination.
3.2 gold atom Extraction
We collect reference commentary from canonical
chess books and annotated online studies. Because
source quality varies, we apply regex filters to re-
move bare move notation, single-word evaluations,
and generic filler, then use an LLM with few-shot
demonstrations to decompose the remainder into
gold atoms: discrete, position-specific factual state-
ments. Each atom is contextual, carrying the full
move sequence from the root position so that it
remains independently verifiable (Appendix B.1).
Annotations that contradict engine evaluation, and
positions offering no concrete positional analysis,
are rejected. Human experts review the resulting
atoms; Section 5 reports a calibration study finding
the gold sets fully complete on 92% and 88% of
sampled positions.
3.3 Verification Architecture
Our fact-checking pipeline operates in three stages
(Figure 2):
Stage 1: Atomic Claim DecompositionThe
generated commentary is first decomposed into
atomic claims(atoms), following the same
principles as gold atom extraction (Sec. 3.2). Each
atom is a position-specific factual statement, with
full positional context. To enable tool-augmented
evaluation, the LLM further breaks down each
candidate atom into one or moreverifiable sub-
claims- specific facts that can be independently
verified by tools. For example, the candidate
atom “Qe4 centralizes the queen and attacks the
bishop on b4” decomposes into two sub-claims:
(1) “Qe4 centralizes the queen”, (2) “Qe4 attacks
the bishop on b4”. We use a lightweight classifier
to assign semantic tags (e.g. quality, positional,
move continuation) to each sub-claim.
Stage 2: Tool-Augmented VerificationEach
atomic claim is verified in a single judge call using
a specialized prompt conditioned on the extracted
tags and equipped withmandatory access to chess
tools. Within this process, the judge evaluates
all associated sub-claims before producing a final
atom-level verdict. Sub-claims within an atom
are verified jointly rather than as independent
propositions: the judge receives the original atom
and all constituent sub-claims together and must
check both their individual truth and any stated
relation among them, such as a setup–consequence
or causal relation, before issuing the atom-level ver-
dict. By grounding verification in deterministic tool
outputs rather than relying on parametric model
knowledge, we substantially reduce chess-specific
hallucination during factual verification. An atomic
4

## PDF Page 5

claim is markedcorrectonly if all constituent sub-
claims are verified as true; if any sub-claim is incor-
rect, the entire candidate atom is marked incorrect.
Tool SuiteWe implement a suite of 15+ chess-
specific verification tools spanning board-state
queries, attack/defense analysis, move simulation,
and engine evaluation; the full tool list is provided
in Appendix B.2. Together, these tools enable the
judge to ground factual verification in deterministic
outputs rather than internal chess knowledge. We
demonstrate an example with one atomic claim
below:
Multi-Tool Verification Example
Atomic Claim:Qe4 centralizes the queen and creates
a dual threat: it attacks the bishop on b4 and prepares
to infiltrate via the e-file. [× 1/3 verified]
✓ centralizes the queen — get_piece_at(e4),
get_squares(queen): moved b1→e4.
× attacks b4 — get_attacks(e4) does not include
b4.
× infiltrates the e-file — get_attacks(e4): file
blocked by the e5 pawn.
Stage 3: Gold Atom MatchingAfter verifi-
cation, the judge compares verified atoms from
the generated commentary against the gold atoms
(Sec. 3.2) to measure coverage of important posi-
tional concepts.
3.4 Evaluation Metrics
Our evaluation computes three complementary met-
rics, one per dimension of Section 3.1.
• Factual Precision:our proxy for factual cor-
rectness. The fraction of atomic claims ver-
ified as factually correct. An atomic claim
is factually correct if and only if all of its
sub-claims are verifiably correct. Claims that
are purely strategic or otherwise not verifiable
through tool calls are excluded: the metric
therefore measures verifiable factual correct-
ness rather than factual correctness in gen-
eral. We also reportsub-claim error rate,
the fraction of verifiable sub-claims that fail
tool-based verification.
• Atomic Recall:our proxy for conceptual cov-
erage. The fraction of gold atoms (from ref-
erence annotations) that are covered by the
generated commentary, computed from Stage
3 matching. Coverage is measured relative
to our annotation set rather than to all valid
expert analysis, so a commentary that devel-
ops a different but sound line is not credited;
any concepts the commentary adds beyond
the gold set is not penalized. Appendix A.3
gives a worked example.
• Move Quality F1:our proxy for move-
quality judgement. The F1 of the commen-
tary’s verdict on the played move against an
engine-derived quality label, treating mistakes
and blunders as the positive class. Accuracy
is uninformative here because the classes are
unbalanced — 224 of 265 scored moves are
sound, so a commentary that never criticises
anything scores 84.5% accuracy and 0 F1.
We score only clearly good and clearly bad
moves, excluding the marginal band where
the label itself is unreliable, and we score the
verdict rather than the reasoning behind it (Ap-
pendix A.1).
4 Experiments
4.1 Experimental Setup
Dataset Size Source Gold Atoms
Textbook 75 Chernev (2003)✓
Candidates50 50 Lichess-Study✓
Critical 200 Lichess+Maia2 ×
Total 325
Table 1: Evaluation datasets. Textbook and Candi-
dates50 include expert-verified gold atoms and support
all three metrics; Critical positions have no reference
annotations and evaluate factual correctness and move
quality only.
Datasets.Table 1 summarizes the three evalua-
tion datasets (N= 325 total). Textbook and Can-
didates50 include expert-verified gold atoms and
support all three metrics; Critical positions are gen-
erated programmatically using Maia2 (Tang et al.,
2024) and evaluate only factual correctness and
move quality. Dataset construction details are pro-
vided in Appendix C.1.
Models.We evaluate six leading proprietary and
open-weight models: GPT-5.4, Claude Opus 4.7,
Gemini 3.1 Pro, DeepSeek V4 Pro, Qwen3-32B,
and Qwen3-8B. The model identifiers are listed in
Table 5. We evaluate all non-Qwen models both
with and without access to chess tools during gen-
eration. The Qwen models are evaluated only in
the tool-free setting and are run in No-Think mode,
5

## PDF Page 6

with reasoning traces disabled, because preliminary
experiments showed that thinking mode produced
degenerate outputs (Appendix C.3).
Commentary generation.Models are prompted
to act as a chess instructor explaining a move to
an intermediate player, receiving only the board
state as a FEN string and the move played. In
the tool-enabled condition they may invoke the
Stockfish-backed tool suite (Table 4) before writ-
ing; otherwise they rely entirely on internal chess
knowledge. Generation settings and the full prompt
are in Appendix C.2.
Evaluation pipeline.All generated commentary
is evaluated using the ACT-Eval framework (Sec-
tion 3) with GPT-5.4 as the judge model, equipped
with the full tool suite. Stockfish 14.1 at depth 18
serves as the backend engine for all tool calls.
4.2 Main Results
Table 2 presents results aggregated across all three
datasets. Tool access substantially reduces fac-
tual errors and largely resolves move-quality judge-
ment; its effect on conceptual coverage (recall) is
model-dependent, and coverage remains limited in
every configuration.
LLMs hallucinate frequently in chess com-
mentary.Without tool access, even frontier
models produce factually unreliable commentary
: sub-claim error rates run from 10.8% (Gemini
3.1 Pro) to 55.5% (Qwen3-8B). These results are
consistent with the well-documented finding that
LLMs lack reliable chess-playing ability (Kolasani
et al., 2025): generating good commentary requires
not just fluency but the ability to identify key ideas
in a position, which in turn demands accurate
board comprehension - recognizing piece locations,
legal moves, tactical patterns, and threats. Errors
in this basic spatial reasoning propagate directly
into the explanations.
Tool access substantially reduces factual er-
rors.Equipping models with chess tools, includ-
ing Stockfish evaluation and variations, legality
checks, piece location queries, and attack/defense
analysis - mitigates a large share of these errors.
GPT-5.4’s sub-claim error rate drops from 22.0%
to 9.2% with tool access, more than halving the
rate of verification failures, and cuts Claude Opus’
by a third. Similar trends are observed on Gemini
3.1 Pro and DeepSeek V4 Pro.
The key insight is that tools shift the burden:
models need not compute internally whether a
square is attacked or a move is legal, and can
concentrate on structuring an explanation around
verified facts. They do not remove the need for
chess understanding: the model must still select
which facts matter, interpret what the tools return,
and assemble them into an explanation, and the
coverage results below show it is precisely this
that remains hard.
Recall remains low across all models.Even the
best configuration, Gemini 3.1 Pro with tools, cov-
ers only 60.9% of expert-identified gold atoms, and
the Qwen models fall below 16%. The effect of
tools is model-dependent: recall is essentially un-
changed for GPT-5.4 (44.6%→44.0%) and Gem-
ini (58.2%→ 60.9%), but rises sharply for Claude
Opus 4.7 (45.3% → 58.3%) and DeepSeek V4
Pro (30.1%→ 57.2%). Verified facts are therefore
not on their own sufficient to surface expert ideas;
whether a model builds on them varies by model.
Identifying the critical ideas in a position remains
the hardest of the three dimensions.
Models detect bad moves unreliably without en-
gine access.Judging move quality is an essential
component of a good explanation. Without engine
access, bad-move detection is weak across all eval-
uated models: treating mistakes and blunders as
the positive class, F1 ranges from 12.5 for GPT-5.4
to 40.9 for Qwen3-32B. Tool access raises F1 to
97.6 for GPT-5.4 and 93.0 for Claude Opus 4.7.
Because the metric compares commentary stance
against engine-derived labels, these gains primarily
demonstrate that models can use engine evidence
to calibrate their move-quality statements, rather
than an improvement in chess evaluation ability.
Appendix A.2 provides the per-class results.
4.3 Comparison with vanilla LLM-as-a-judge
To test whether the failure illustrated in Figure 1 is
systematic rather than anecdotal, we score 500 com-
mentaries, stratified across five generators, with
both GCC-Eval (Kim et al., 2025) and ACT-Eval.
ACT-Eval flags 264 of them as majority-erroneous
(sub-claim error rate≥0.5 ). On exactly these com-
mentaries, GCC-Eval still awards high relevance
(≥4/5 ) to 39.8% (95% CI 34.1–45.8) and high
completeness to 25.0% (20.1–30.5). This confirms
that the failure mode illustrated in Figure 1 oc-
curs systematically rather than in isolated cases.
ACT-Eval addresses it by replacing both subjective
6

## PDF Page 7

Table 2:Combined ACT-Eval Resultsacross all datasets.Error Rateis the fraction of sub-claims that fail
verification;Precisionis the fraction of atoms that are factually correct;Recallis the fraction of gold reference
atoms covered, computed only on datasets with gold reference annotations;Quality-F1is the F1 score for detecting
bad (mistake/blunder) moves, on positions excluding inaccuracies. Bracketed ranges are 95% bootstrap confidence
intervals (B=10,000 resamples, clustered at the position level). Human calibration suggests that the reported error
rates may be conservative. NT = No-Think mode.
Model Tools Error Rate(N= 325)Precision(N= 325)Recall(N= 125)Quality-F1(N= 265)
GPT-5.4 ✓9.2[7.8, 10.6]59.4[56.3, 62.4]44.0[37.0, 50.9]97.6[93.6, 100.0]
× 22.0[19.9, 24.1]53.9[50.6, 57.2]44.6[37.9, 51.4]12.5[2.7, 22.8]
Claude Opus 4.7 ✓13.4[12.1, 14.8]56.4[54.0, 58.7]58.3[51.8, 64.6]93.0[86.7, 97.9]
× 20.8[18.8, 22.8]55.3[52.4, 58.2]45.3[38.5, 51.9]22.2[10.1, 34.3]
Gemini 3.1 Pro ✓7.5[5.6, 9.5]74.1[70.0, 78.1]60.9[53.7, 68.2]50.0[27.6, 68.4]
× 10.8[8.7, 13.0]74.3[70.6, 77.7]58.2[51.7, 64.6]22.2[5.6, 38.1]
DeepSeek V4 Pro ✓14.4[12.6, 16.3]57.1[53.9, 60.2]57.2[50.2, 64.2]64.3[47.6, 77.8]
× 36.7[33.3, 40.1]40.5[37.0, 44.1]30.1[23.9, 36.6]23.3[13.4, 32.8]
Qwen3-8B (NT) × 55.5[52.2, 58.7]22.0[19.0, 25.2]13.9[9.3, 18.9]27.6[17.1, 37.8]
Qwen3-32B (NT) × 44.1[40.7, 47.4]24.7[22.0, 27.5]16.0[11.8, 20.6]40.9[29.7, 51.0]
dimensions with verifiable ones: relevance with fac-
tual precision, computed over atomic claims each
checked against the board, and completeness with
atomic recall against expert-verified gold atoms.
We develop this comparison further in Appendix
D.3.
5 Human Calibration
To validate that the ACT-Eval judges align with
expert human assessment, we conduct two cali-
bration studies targeting the two judge-dependent
metrics: (i) factual correctness (Stage 2) and (ii)
atomic recall against gold references (Stage 3).
Participants.Four chess players with Lichess
blitz Elo between 1800-2200 participated in the
study. All four completed Study 1, while two
completed Study 2. Annotators worked through
a purpose-built interface that presented the board
diagram, FEN, and engine analysis alongside the
LLM commentary or claim under review, and they
were blinded to the judge’s verdicts.
5.1 Study 1: Claim Verification
We assess whether the judge’s per-atom verdict
agrees with expert human judgement. We draw
50 atomic claims from the evaluation corpus
using stratified sampling across different models
and judge verdicts (30% judge-correct, 70%
judge-incorrect; fixed seed) and place them in
randomized order. For each item, annotators (a)
issued a verdict on a four-point scale (Correct /
Mostly correct / Incorrect / Cannot determine) and
(b) reported confidence (low/medium/high).
Since the judge produces binary labels and
marks an atom incorrect whenever any sub-claim
fails verification (Section 3.3), mostly correct
human verdicts are mapped to incorrect for
agreement analysis, consistent with the judge’s
own aggregation rule.
Judge agreement approaches inter-human
variability.We measure agreement between the
judge’s binary verdict and human annotators on
the 50 sampled claims. Per-annotator agreement
with the judge ranges from 69% to 83%, with a
macro-average of 74.5% across the four annotators.
Pairwise agreement between annotators ranges
from 73% to 91%. This indicates that the judge
falls within the range of inter-human agreement
on the task.
Pairwise Cohen’sκ ranges from 0.107 to 0.697,
while Fleiss’κ is 0.285. Because the sample is 70%
judge-incorrect by design, these chance-corrected
measures are prevalence-sensitive and should be
interpreted alongside raw agreement.
The judge is conservative but reliable at
detecting errors.When the judge marks a
claimincorrect, annotators agree 83–94% of
the time: errors flagged by the judge are almost
always real errors. When it marks a claimcorrect,
agreement drops to 14–57%. The judge therefore
catches many genuine errors but also misses errors
identified by human annotators, suggesting that
the reported atom error rates in Table 2 may be
conservative rather than exact.
7

## PDF Page 8

5.2 Study 2: Commentary Coverage
We evaluate whether the judge’s recall metric
aligns with expert human assessment over 25
position–move pairs. The task proceeds in two
phases. In thecompleteness check, annotators
are shown the gold atoms and judge whether
they cover the most important observations about
the move (fully / partially / no). Annotators can
optionally add missing key points, which are
appended to the gold set. This provides a sanity
check on the quality of our extracted gold atoms.
Next, in thecoverage annotation, annotators are
shown an LLM-generated commentary (sampled
across models) and indicate, for each gold atom (in-
cluding any additions), whether it is covered by the
commentary. Human recall is computed as the frac-
tion of (augmented) gold atoms judged covered.
Gold atoms serve as adequate coverage targets.
Gold atoms are extracted from grandmaster
commentary, filtered, and decomposed via the
pipeline of Section 3.2. Across the 25 sampled
positions, the two annotators rated the gold set as
fully complete in 92% and 88% of cases respec-
tively; the remaining items were marked partially
complete, typically with a single additional point
appended. This validates the extracted gold atoms
as adequate coverage targets.
Judge recall correlates strongly with expert hu-
mans.The judge’s per-position recall correlates
with the two annotators at Pearsonr= 0.732 and
r= 0.749 . The annotators themselves agree at
r= 0.835 , indicating that the judge-human gap is
small relative to the inherent variability of the task.
The judge applies a stricter coverage threshold
than human experts: mean judge recall over the
sample is 0.33, compared to 0.41–0.47 for the two
annotators, with the gap consistent across positions.
Recall scores in Table 2 should accordingly be
read as lower bounds on true coverage.
6 Analysis
6.1 Error Analysis
Figure 3 breaks down factual errors across five cat-
egories (Appendix B.3), normalized by decisive
sub-claims. Open-weight models are dominated by
board comprehension and legality failures: pieces
hallucinated on wrong squares, misidentified at-
tackers, illegal continuations, this indicates weak
internal representations of the board state itself.
Frontier models largely avoid these static failures
Figure 3: Factual error breakdown by category across
models, normalized by total decisive sub-claims.
but still err in multi-move variations without tool
access: GPT-5.4 and Claude Opus 4.7 generate
plausible continuations that become inconsistent
after several moves, showing that linguistic flu-
ency does not extend to maintaining board state
over long-horizon sequences. Tool augmentation
shifts the distribution rather than uniformly shrink-
ing it. Legality checks and board-state queries
largely eliminate low-level hallucinations, leaving
errors concentrated in tactical reasoning: models
misjudge whether an idea works, overlook defen-
sive resources, or hallucinate forcing continuations.
Errors in the quality-evaluation category become
rare, consistent with the Move Quality F1 gains in
Table 2.
6.2 Ablation Study on Tool Augmentation
To isolate the contribution of tools to the judge, we
hold decomposition fixed and re-verify the same
sub-claims with GPT-5.4 without tool access. On
29 claims from Study 1 that all four annotators
marked incorrect with high confidence — a clean
set of confirmed errors — ACT-Eval misses 21%,
against 48% for the no-tool ablation. Tool augmen-
tation therefore accounts for most of the judge’s
error-detection ability, and the residual 21% is fur-
ther evidence that reported atom error rates are
lower bounds.
8

## PDF Page 9

Limitations
Tool-suite coverage.Our verification framework
relies on a fixed set of chess-specific tools. Human
calibration shows that ACT-Eval still misses some
factual errors. These missed errors are not con-
fined to a single category; they occur across board
comprehension, legality, tactical reasoning, and
evaluation-related claims. Because ACT-Eval can
both miss factual errors and reject valid claims, its
reported error rates are judge-dependent estimates
rather than formal lower bounds. Human calibra-
tion nevertheless shows that some expert-identified
errors are missed. Expanding the suite, particularly
for long-horizon variation checking and endgame-
specific patterns, is a natural direction for closing
this gap.
The framework still inherits LLM-judge limi-
tations.Although tools reduce reliance on the
judge’s internal chess knowledge, the judge still
interprets claims, selects tools and tool-arguments,
and aggregates evidence. Appendix D.2 documents
failures in both directions on the same claims: er-
rors the GPT-5.4 judge accepts that an independent
Gemini judge catches, and valid claims it rejects
by misreading tool output. The deterministic tools
returned correct evidence in both cases; the verifi-
cation procedure around them failed.
LLM-based decomposition can introduce errors.
ACT-Eval relies on an LLM to split commentary
into atomic claims. This step can produce incorrect
or under-contextualized atoms, especially when
claims depend on earlier sentences, implicit move
sequences, or surrounding tactical context. If an
atom loses necessary context, the verification stage
may incorrectly reject it.
Gold atoms are incomplete approximations of
expert understanding.The expert-verified gold
atoms capture many salient tactical and strategic
ideas, but chess explanations are open-ended and
multiple valid analyses may exist for the same
move. Atomic recall should therefore be inter-
preted as coverage relative to our annotation set,
not as an absolute measure of all possible expert
insight.
Evaluation scale.The benchmark contains 325
position–move pairs, with gold atoms for 125,
while the human calibration studies cover 50
atomic claims and 25 commentaries. These sam-
ples support calibrated comparisons among the
evaluated systems but do not establish performance
across the full diversity of chess positions, com-
mentary styles, or annotators.
Evidence is chess-specific.We frame ACT-Eval
as a template for domains where part of the truth
is computable and part requires expert judgement,
but we validate it only on chess. Transfer requires
both a deterministic oracle for the verifiable com-
ponent and expert annotation for the rest; whether
those conditions are commonly met is left to future
work.
Acknowledgments
We thank Amey Bhat, Praveen Iyer, Sambhu Karu-
manchi, and Sanskar Jaiswal for providing expert
chess annotations.
9

## PDF Page 10

References
I Chern, Steffi Chern, Shiqi Chen, Weizhe Yuan, Ke-
hua Feng, Chunting Zhou, Junxian He, Graham Neu-
big, Pengfei Liu, and 1 others. 2023. Factool: Fac-
tuality detection in generative ai–a tool augmented
framework for multi-task and multi-domain scenar-
ios.arXiv preprint arXiv:2307.13528.
Irving Chernev. 2003.Logical Chess: Move by Move:
Every Move Explained. Batsford, London.
Esin Durmus, He He, and Mona Diab. 2020. Feqa: A
question answering evaluation framework for faith-
fulness assessment in abstractive summarization. In
Proceedings of the 58th annual meeting of the as-
sociation for computational linguistics, pages 5055–
5070.
Alexander Richard Fabbri, Chien-Sheng Wu, Wenhao
Liu, and Caiming Xiong. 2022. Qafacteval: Im-
proved qa-based factual consistency evaluation for
summarization. InProceedings of the 2022 Confer-
ence of the North American Chapter of the Associ-
ation for Computational Linguistics: Human Lan-
guage Technologies, pages 2587–2601.
Tobias Falke, Leonardo FR Ribeiro, Prasetya Ajie
Utama, Ido Dagan, and Iryna Gurevych. 2019. Rank-
ing generated summaries by correctness: An interest-
ing but challenging application for natural language
inference. InProceedings of the 57th annual meet-
ing of the association for computational linguistics,
pages 2214–2220.
Xidong Feng, Yicheng Luo, Ziyan Wang, Hongrui Tang,
Mengyue Yang, Kun Shao, David Mguni, Yali Du,
and Jun Wang. 2023. Chessgpt: Bridging policy
learning and language modeling.Advances in Neural
Information Processing Systems, 36:7216–7262.
Niklas Fiekas. 2022. python-chess: a chess library for
Python. GitHub repository.
Harsh Jhamtani, Varun Gangal, Eduard Hovy, Graham
Neubig, and Taylor Berg-Kirkpatrick. 2018. Learn-
ing to generate move-by-move commentary for chess
games from large-scale social forum data. InPro-
ceedings of the 56th Annual Meeting of the Associa-
tion for Computational Linguistics (V olume 1: Long
Papers), pages 1661–1671.
Jaechang Kim, Jinmin Goh, Inseok Hwang, Jaewoong
Cho, and Jungseul Ok. 2025. Bridging the gap be-
tween expert and language models: Concept-guided
chess commentary generation and evaluation. InPro-
ceedings of the 2025 Conference of the Nations of
the Americas Chapter of the Association for Compu-
tational Linguistics: Human Language Technologies
(V olume 1: Long Papers), pages 9497–9516.
Sai Kolasani, Maxim Saplin, Nicholas Crispino, Kyle
Montgomery, Jared Quincy Davis, Matei Zaharia,
Chi Wang, and Chenguang Wang. 2025. Llm
chess: Benchmarking reasoning and instruction-
following in llms through chess.arXiv preprint
arXiv:2512.01992.
Wojciech Kry´sci´nski, Bryan McCann, Caiming Xiong,
and Richard Socher. 2020. Evaluating the factual
consistency of abstractive text summarization. In
Proceedings of the 2020 conference on empirical
methods in natural language processing (EMNLP),
pages 9332–9346.
Andrew Lee, David Wu, Emily Dinan, and Mike Lewis.
2022. Improving chess commentaries by combining
language models with symbolic reasoning engines.
arXiv preprint arXiv:2212.08195.
Leela Chess Zero. 2026. Leela chess zero: Open
source neural network based chess engine. https:
//lczero.org/. Accessed: 2026-05-25.
Lichess. 2026. Lichess accuracy metric. https://
lichess.org/page/accuracy. Accessed: 2026-08-
03.
Chin-Yew Lin. 2004. Rouge: A package for automatic
evaluation of summaries. InText summarization
branches out, pages 74–81.
Yang Liu, Dan Iter, Yichong Xu, Shuohang Wang,
Ruochen Xu, and Chenguang Zhu. 2023. G-eval:
Nlg evaluation using gpt-4 with better human align-
ment. InProceedings of the 2023 conference on
empirical methods in natural language processing,
pages 2511–2522.
Joshua Maynez, Shashi Narayan, Bernd Bohnet, and
Ryan McDonald. 2020. On faithfulness and factu-
ality in abstractive summarization. InProceedings
of the 58th annual meeting of the association for
computational linguistics, pages 1906–1919.
Sewon Min, Kalpesh Krishna, Xinxi Lyu, Mike Lewis,
Wen-tau Yih, Pang Koh, Mohit Iyyer, Luke Zettle-
moyer, and Hannaneh Hajishirzi. 2023a. Factscore:
Fine-grained atomic evaluation of factual precision
in long form text generation. InProceedings of the
2023 conference on empirical methods in natural
language processing, pages 12076–12100.
Sewon Min, Kalpesh Krishna, Xinxi Lyu, Mike Lewis,
Wen-tau Yih, Pang Koh, Mohit Iyyer, Luke Zettle-
moyer, and Hannaneh Hajishirzi. 2023b. FActScore:
Fine-grained atomic evaluation of factual precision
in long form text generation. InProceedings of the
2023 Conference on Empirical Methods in Natural
Language Processing, pages 12076–12100, Singa-
pore. Association for Computational Linguistics.
OpenAI. 2024. Learning to reason with LLMs. OpenAI
o1 system card and technical report.
Kishore Papineni, Salim Roukos, Todd Ward, and Wei-
Jing Zhu. 2002. Bleu: a method for automatic evalu-
ation of machine translation. InProceedings of the
40th annual meeting of the Association for Computa-
tional Linguistics, pages 311–318.
10

## PDF Page 11

David Silver, Aja Huang, Chris J. Maddison, Arthur
Guez, Laurent Sifre, George van den Driessche, Ju-
lian Schrittwieser, Ioannis Antonoglou, Veda Pan-
neershelvam, Marc Lanctot, Sander Dieleman, Do-
minik Grewe, John Nham, Nal Kalchbrenner, Ilya
Sutskever, Timothy Lillicrap, Madeleine Leach, Ko-
ray Kavukcuoglu, Thore Graepel, and Demis Hass-
abis. 2016. Mastering the game of Go with deep neu-
ral networks and tree search.Nature, 529(7587):484–
489.
Stockfish. 2024. Stockfish: A strong open source chess
engine. Open-source chess engine.
Annalisa Szymanski, Noah Ziems, Heather A Eicher-
Miller, Toby Jia-Jun Li, Meng Jiang, and Ronald A
Metoyer. 2025. Limitations of the llm-as-a-judge
approach for evaluating llm outputs in expert knowl-
edge tasks. InProceedings of the 30th international
conference on intelligent user interfaces, pages 952–
966.
Zhenwei Tang, Difan Jiao, Reid McIlroy-Young, Jon
Kleinberg, Siddhartha Sen, and Ashton Anderson.
2024. Maia-2: A unified model for human-ai align-
ment in chess.Advances in Neural Information Pro-
cessing Systems, 37:20919–20944.
Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten
Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou,
and 1 others. 2022. Chain-of-thought prompting elic-
its reasoning in large language models.Advances
in neural information processing systems, 35:24824–
24837.
Jerry Wei, Chengrun Yang, Xinying Song, Yifeng Lu,
Nathan Hu, Jie Huang, Dustin Tran, Daiyi Peng,
Ruibo Liu, Da Huang, and 1 others. 2024. Long-
form factuality in large language models.Advances
in Neural Information Processing Systems, 37:80756–
80827.
Qianfeng Wen, Zhenwei Tang, and Ashton Ander-
son. 2025. Chessqa: Evaluating large language
models for chess understanding.arXiv preprint
arXiv:2510.23948.
Hongyu Zang, Zhiwei Yu, and Xiaojun Wan. 2019. Au-
tomated chess commentator powered by neural chess
engine. InProceedings of the 57th Annual Meet-
ing of the Association for Computational Linguistics,
pages 5952–5961, Florence, Italy. Association for
Computational Linguistics.
Tianyi Zhang, Varsha Kishore, Felix Wu, Kilian Q
Weinberger, and Yoav Artzi. 2019. Bertscore: Eval-
uating text generation with bert.arXiv preprint
arXiv:1904.09675.
A Metric Definitions
A.1 Move Quality
Move Quality F1 compares an engine-derived label
for the played move against the stance the commen-
tary takes toward it.
Deriving move quality from the engine.Chess
engines such as Stockfish score a position incen-
tipawns, where 100 centipawns is roughly the value
of one pawn. A move’s centipawn loss – how much
worse the position becomes relative to the engine’s
preferred move – cannot be thresholded directly, be-
cause the same loss carries different consequences
depending on the position. Giving up 100 cen-
tipawns in a level position can convert a draw into
a loss, whereas the same concession in a position
that is already overwhelmingly won changes noth-
ing about the likely outcome. Following (Lichess,
2026), we therefore first map the evaluationc (in
centipawns, from the perspective of the side to
move) to an estimated win probability,
Win% = 50+50
 2
1 + exp(−0.00368208·c) −1

,
and define wp_loss = Win%(s,a ∗)−Win%(s,a)
for played movea and engine best move a∗. We
bin wp_loss using the thresholds Lichess applies
when annotating games,2 so our labels match what
a standard public analysis tool reports:good( ≤
10),inaccuracy( 10–20),mistake( 20–30),blunder
(>30).
Commentary stance.Decomposition extracts
the stance toward the played move asgood,bad,
orinconclusive(no explicit judgement), resolv-
ing negations so that “not the best” maps togood.
Judgements about alternatives or about the position
as a whole are excluded.
Matching.We score commentary on clearly
good and clearly bad moves only, excluding the
60 of 325 positions whose engine label falls in the
inaccuracyband ( 10<wp_loss≤20 ), leaving
n=265. Nearly all of these excluded positions (59
of 60) lie in the Critical set, which by design sam-
ples positions where Maia2 predicts an inaccuracy
or mistake; the remaining one is in Candidates50,
and none are in Textbook. Human annotators rou-
tinely disagree with the engine at this margin, often
for sound practical reasons; scoring stance there
2https://github.com/lichess-org/lila/blob/
master/modules/tree/src/main/Advice.scala
11

## PDF Page 12

would measure agreement with a cutoff rather than
whether a model can tell a good move from a bad
one. On the remaining positions, agoodlabel is
satisfied by agoodorinconclusivestance, since
commentary that explains a sound move without
editorialising is not in error, whilemistakeandblun-
derrequire an explicitbadstance, since failing to
flag a losing move is a substantive failure.
A.2 Move Quality: Per-Class Results
Table 3 decomposes F1bad intoQuality-Precision
(of the moves a commentary called bad, how many
were bad) andQuality-Recall(of the actually bad
moves, how many it caught). We use the hyphen-
ated names throughout to distinguish these from
Factual Precision and Atomic Recall, which mea-
sure unrelated quantities.
The no-tool failures take two distinct forms.
GPT-5.4 and Claude Opus 4.7 flag close to the right
number of moves ( 39 and 40, against 41 actual)
but largely the wrong ones, with Quality-Precision
and Quality-Recall both near 20% — the signa-
ture of guessing at roughly the correct rate. The
Qwen models instead over-flag, calling 82 and 91
of 265 moves bad; this buys Quality-Recall (41.5
and 65.9) while Quality-Precision collapses, and
the false alarms on sound moves are what push their
accuracy below the 84.5% majority-class baseline.
Tool-augmented frontier models are calibrated in
both senses: GPT-5.4 predicts 43 bad moves and
Claude45, against41.
The positive class has small support ( 41 posi-
tions), so intervals are wide and the robust claim
is the tool-versus-no-tool contrast rather than fine
rankings among models. GPT-5.4 with tools has
a degenerate Quality-Recall interval because it
caught every bad move in every bootstrap resample.
A.3 Atomic Recall
Atomic Recall is a proxy for conceptual coverage:
it measures how many of our annotated expert ob-
servations a commentary mentions. Three conse-
quences follow.
First, coverage is bounded by the annotation.
Gold atoms are extracted from a single expert
source per position, and chess positions admit mul-
tiple sound analyses; a commentary that pursues
a different but valid line receives no credit for it.
Recall is therefore coverage oftheseexpert obser-
vations, not of all expert insight available in the
position.
Second, recall does not penalize what a com-
mentary adds. A commentary can match every
gold atom while surrounding them with generic or
irrelevant material. Factual Precision constrains
whether the additions are true, but neither metric
asks whether they were worth saying.
Third, matching is performed by an LLM judge.
Our calibration study (Section 5) finds that the
judge applies a stricter threshold than human anno-
tators (0.33 against 0.41–0.47), so reported recall
is a lower bound on true coverage.
We now provide an example : the following pair
illustrates the distinction between commentaries
high and low recall: both commentaries pass fac-
tual verification, but only one recovers the point of
the move.
Position:
8/pn2Q3/1p1p2pk/2pP2rp/P1P2q2/1NP5/6B1/2R4K
b - - 15 47
Move:Qh4+
Gold atoms:
1.Qh4+forces White’s king to move tog1.
2. After Qh4+ and 48.Kg1, Black can win the
queen byRxg2+.
High coverage (recall = 1.0).
“Qh4+ is a forcing move that sets up a brilliant
discovered attack to win the white queen. After
the forcedKg1, Black will playRxg2+, sacrificing
the rook with check. This clears the g5 square,
opening the h4–e7 diagonal for the black queen
to capture White’s undefended queen one7.”
Both gold atoms are matched: the commentary
names the forced king move and the Rxg2+ re-
source that wins the queen.
Low coverage (recall = 0.0).
“Qh4+ is the strongest move because it drags
Black’s queen fromf4 to a square where White
cannot challenge it, while forcing the white king
to react. From h4 the queen immediately eyes
h2, and with the rook already controlling the g-
file, Black’s attack becomes decisive: after a nat-
ural move like Bh3, Black has Qxh3 mate, and
after Kg1 Black keeps a huge winning attack with
threats like Qh2+. It’s a precise move that turns
Black’s active queen and rook into a direct mating
net against the exposed king.”
This commentary is fluent, its individual claims
are factually defensible, and its overall verdict on
the move is correct. It nonetheless matches neither
gold atom: it does not identify Kg1 as forced, and
it never finds Rxg2+, the concrete resource that
decides the game.
12

## PDF Page 13

Table 3:Move quality assessment.Treating move-quality assessment as binary detection ofbadmoves (mis-
take/blunder vs. good), on positions excluding inaccuracies. Abadprediction requires an explicitbadstance;
goodandinconclusiveboth count as not-bad, so silence on a losing move is a miss. Bracketed ranges are 95%
position-clustered bootstrap CIs (B=10,000). NT = No-Think mode.
Model Tools Precision Recall Quality-F1
GPT-5.4 ✓95.3[88.0, 100.0]100.0[100.0, 100.0]97.6[93.6, 100.0]
× 12.8[2.8, 24.3]12.2[2.9, 23.3]12.5[2.7, 22.8]
Claude Opus 4.7 ✓88.9[78.8, 97.6]97.6[91.7, 100.0]93.0[86.7, 97.9]
× 22.5[9.8, 36.1]22.0[9.8, 35.0]22.2[10.1, 34.3]
Gemini 3.1 Pro ✓56.2[30.8, 81.2]45.0[23.1, 66.7]50.0[27.6, 68.4]
× 25.0[6.2, 45.5]20.0[5.0, 37.0]22.2[5.6, 38.1]
DeepSeek V4 Pro ✓50.0[33.3, 66.7]90.0[75.0, 100.0]64.3[47.6, 77.8]
× 13.9[7.7, 20.8]71.4[50.0, 90.0]23.3[13.4, 32.8]
Qwen3-8B (NT) × 20.7[12.2, 30.0]41.5[26.7, 56.7]27.6[17.1, 37.8]
Qwen3-32B (NT) × 29.7[20.5, 39.3]65.9[51.0, 80.4]40.9[29.7, 51.0]
B Framework Details
B.1 Golden Atom Extraction
Golden Atom Extraction Example
Original annotation:“Nxd7 removes one of the
defenders of the knight on f6, which is a typical tac-
tical theme in such positions. After the expected
Nh5, White can capture the bishop on g6, open-
ing up Black’s king. Controlling the center remains
paramount in the middlegame.”
× BAD (non-contextual — later atoms lose move
context):
• Nxd7 removes one of the defenders of the
knight on f6.
• After Nh5, White can capture on g6. ← Miss-
ing context: after what?
• Capturing on g6 opens Black’s king. ← After
which moves?
• “which is a typical tactical theme in such
positions” — generic, not position-specific
• “Controlling the center remains paramount in
the middlegame” — not relevant to this move
✓GOOD (contextual, standardized):
• Nxd7 removes one of the defenders of the
knight on f6.
• After Nxd7 Nh5, White can capture the bishop
on g6.
• After Nxd7 Nh5, capturing on g6 opens up
Black’s king to attack.
B.2 Tool-augmented Verification
Our verification framework exposes a collection
of chess-specific tools designed to support fine-
grained factual checking of generated commentary.
The tools operate over FEN-encoded positions and
return structured outputs that can be chained to-
gether by the judge model during verification. We
group the tools into five categories: (i) board-state
and legality queries, (ii) attack and defense queries,
(iii) geometric reasoning, (iv) move-variation simu-
lation, and (v) engine analysis queries.
Importantly, many commentary claims require
composing multiple tools rather than relying on
a single engine score. For example, verifying a
claim about a tactical threat may involve checking
move legality, simulating a continuation, evaluat-
ing resulting attacks, and comparing engine assess-
ments before and after the sequence. This modular
design allows ACT-Eval to verify diverse classes
of chess claims while minimizing reliance on the
judge model’s internal chess knowledge.
B.3 Error Taxonomy
We define five error categories used in Figure 3:
• Board comprehension: Failures to accurately
represent the static board configuration, in-
cluding piece identity, location, and structural
properties (e.g., open vs. blocked files), re-
flecting an incorrect or incomplete internal
representation of the position.
• Legality: Failures to track board state across
moves, resulting in proposed moves or se-
quences that are not legally playable from the
given position.
• Quality evaluation: Incorrect assessments
of move strength or positional advantage that
13

## PDF Page 14

Table 4:Tool suite.We implement a set of tools that enables the LLM judge to verify the factual correctness of
diverse chess claims through chained tool calls.
Category Tool Purpose
Position Queryget_piece_at(fen, sq) Return the piece on a given square
get_legal_moves(fen) List all legal moves in the position
is_check(fen) Determine whether the side to move is in check
get_material(fen) Compute material balance / piece counts
get_squares(fen, piece, color) Find locations of a piece type
Attack / Defenseget_attacks(fen, sq) List squares attacked by a piece on a square
get_attackers(fen, sq) List pieces attacking a square
count_attackers_defenders(fen, sq) Count attacking and defending pieces on a square
is_pinned(fen, sq) Check whether a piece is pinned
check_threat(fen, move) Verify existence of a tactical or strategic threat
Geometrycheck_ray_alignment(sq_a, sq_b) Test alignment along ranks, files, or diagonals
check_open_file(fen, file, color) Check if a file is half-open
Variationstry_variation(fen, moves) Simulate a move sequence
Engine Analysiseval_move(fen, move) Evaluate move quality (e.g., win probability loss)
get_engine_eval(fen, move) Get Stockfish evaluation of the move and best move
get_top_moves(fen, n) Return top-nengine-recommended moves
compare_moves(fen, m_a, m_b) Compare relative quality of two moves
contradict engine analysis, including invalid
positional comparisons (e.g., claiming a fea-
ture changes when it does not).
• Tactical reasoning: Errors in reasoning about
the dynamic consequences of a position, such
as asserting nonexistent threats or claiming
a move is forced despite viable alternatives,
often downstream of board comprehension
failures.
•Other: Residual category for all other errors.
B.4 Prompts
Decomposition prompt
Extract atomic factual claims from a chess move explanation.
CRITICAL: ONE CLAIM PER ATOM. Each atom must contain
exactly ONE verifiable fact. \
If a sentence contains multiple claims, split it into
separate atoms.
CRITICAL: Extract ONLY positional/tactical facts about the
move or resulting position on the board. \
Drop historical facts (dates, tournaments, "X defeated Y"),
attributions ("Gunsberg wrote...", \
"Lasker called..."), player-choice biography ("Lasker
evaded this line"), and opening-popularity \
or reception claims – these are not board-verifiable.
EXAMPLE – given this text:
"Bf3 allows Black to play Bf5, skewering the queen on b1
and the knight on c3."
BAD (compound claims):
- "Bf3 allows Black to play Bf5, skewering the queen on b1
and the knight on c3."
GOOD (atomic claims - one fact each):
- "Bf3 would allow Black to play Bf5"
- "After Bf3 Bf5, the white queen is on b1"
- "After Bf3 Bf5, there is a white knight on c3"
- "After Bf3 Bf5, the bishop on f5 skewers the queen on b1
and knight on c3"
CONTEXTUAL ATOMS: Each atom must be self-contained with
full positional context. \
If an atom references a position after a sequence of moves,
include the FULL \
preceding move sequence.
EXAMPLE – given this text:
"Nxd7 removes one of the defenders of the knight on f6.
After the expected Nh5, \
White can capture the bishop on g6."
BAD (later atoms lose context):
- "Nxd7 removes one of the defenders of the knight on f6."
- "After Nh5, White can capture the bishop on g6." <- Nh5
from where?
GOOD (each carries full move sequence from root):
- "Nxd7 removes one of the defenders of the knight on f6."
- "After Nxd7 Nh5, White can capture the bishop on g6."
CRITICAL: For consequences of move sequences, ALWAYS
include the complete sequence.
PLAN ATOMS: When the commentary states a multi-move plan
ending in a target \
break/idea, each atom must carry the full plan sequence –
never refer to a \
future square in isolation (e.g., "the a-pawn advances from
c5 to c4" is WRONG \
if c5 is itself a future state).
EXAMPLE – move played is a6, commentary:
"Black's plan is a6, Ba7, 0-0, which will lead to the pawn
break with d5."
BAD (strips the plan sequence):
- "Black plans Ba7"
- "Black plans 0-0"
- "Black will play d5" <- d5 from which position?
GOOD (each atom carries the plan):
- "After a6, Black's plan continues with Ba7 and 0-0."
- "After a6, Ba7, 0-0, Black can play the pawn break d5."
ALTERNATIVES: If the commentary mentions an ALTERNATIVE
move to the played move \
(e.g., "Instead, White should play Nd5..."), put those
claims under an \
`alternatives`entry keyed by the alternative move's SAN.
Atoms under an \
14

## PDF Page 15

alternative are automatically anchored to the position
AFTER that alternative \
move – do NOT prefix them with "If White plays Nd5 instead".
Just state the \
fact: "Nd5 attacks the bishop on e7".
RULES:
1. ONE claim per atom - split compound claims into separate
atoms
2. Be specific – include piece names, squares, and concrete
assertions
3. Group logically connected setup+consequence ONLY if they
're inseparable
4. Each atom must be self-contained – carry the FULL move
sequence from the root \
AND any premises/antecedents from surrounding sentences. A
conditional ("X would \
support Y" when X is illegal) must include its premise or
be dropped; a consequence \
of a prior move sequence must restate the sequence.
5. Ignore stylistic flourishes, stance/tone claims ("an
attacking move", "a \
defensive idea", "weakens/strengthens the position", "
improves/worsens the \
position", "creates pressure"), and author/player mental-
state claims ("White \
feared X", "Black intended Y") – these are not position
facts. Even negated \
versions ("does not weaken the position") are still stance
claims and must be \
dropped.
6. Ignore generic chess philosophy not applied to this
position, and all non-positional \
fluff (history, attribution, biography, opening popularity
– see CRITICAL note above)
Also determine the author's OVERALL stance toward the
played move itself \
(ignore alternatives, threats, and side comments):
- "good": author presents the move as decent, solid, strong,
best, or otherwise \
acceptable. A "decent but not best" stance is still good.
- "bad": author presents the move as a mistake, blunder,
inaccuracy, dubious, \
or otherwise wrong.
- "inconclusive": no clear stance, or purely descriptive
with no quality judgement.
Handle negations correctly ("not a bad move" = good; "not
the best" = good; \
"far from ideal" = bad).
Output valid JSON with claims grouped by logical assertions,
plus the overall \
move polarity. Alternatives go in a separate`alternatives`
block:
{
"move_polarity": "good" | "bad" | "inconclusive",
"claims": [
{
"claim_text": "Complete sentence(s) making this
assertion",
"atoms": ["Atomic fact 1", "Atomic fact 2"]
}
],
"alternatives": [
{
"move": "Nd5",
"move_polarity": "good" | "bad" | "inconclusive",
"relative_claim": "better" | "worse" | "inconclusive",
"claims": [
{
"claim_text": "Complete sentence(s) about this
alternative",
"atoms": ["Atomic fact referencing the position
AFTER this alt move"]
}
]
}
]
}
EXAMPLE OUTPUT:
{
"move_polarity": "bad",
"claims": [
{
"claim_text": "Bf3 is a blunder because it allows
Black to play Bf5, skewering the queen on b1 and the
rook on d1.",
"atoms": [
"Bf3 is a blunder",
"Bf3 allows Black to play Bf5",
"After Bf3 Bf5, the white queen is on b1",
"After Bf3 Bf5, the white rook is on d1",
"After Bf3 Bf5, the bishop on f5 skewers the queen
on b1 and rook on d1"
]
}
],
"alternatives": [
{
"move": "Nd5",
"move_polarity": "good",
"relative_claim": "better",
"claims": [
{
"claim_text": "Instead, White should have played
Nd5, attacking the bishop on e7.",
"atoms": ["Nd5 attacks the bishop on e7"]
}
]
}
]
}
Classification prompt
Classify chess claim atoms into semantic categories.
OUTPUT FORMAT: JSON array of category strings
CATEGORIES:
- quality: Move quality assessment (good, bad, blunder,
strong, excellent, mistake)
- strategic: Subjective/unverifiable claims (pressure,
coordination, most active, best square, initiative)
- comparison: Comparing alternatives (better, worse,
instead, rather than)
- material: Material balance (wins material, sacrifice,
captures, material advantage)
- tactic: Tactical motifs (pin, fork, skewer, discovered
attack, trap)
- threat: Threats and attacks (threatens, targeting,
attacks)
- positional: Strategic concepts (outpost, weak square,
pawn structure, open file, center control)
- piece_placement: Piece locations (on square, to square,
develops, moves to)
- defender: Defense claims (defends, protects, removes
defender, undefended)
- move_sequence: Multi-move sequences (after X Y, variation,
line, sequence)
- plan: Multi-move plans by same side (intends c3 d4, plans
Nf3 Bg5)
- preparing: Setting up moves (preparing Nf6, ready to play
d4, sets up castling)
- supports: Enabling moves (supports castling, enables Nd5,
allows quick development)
- continuation_move: Same-side continuations (After O-O
White can play Re1)
- prevents: Prevention claims (prevents Bg5, stops castling
)
- opens_file: Opening files/diagonals (opens the e-file,
opens long diagonal)
- forced_best: Claims a move is mandatory due to material/
tactical necessity ("must play X", "forced to", "has
no choice")
- general: Claims that don't fit any category above (use
only as a last resort)
EXAMPLES:
INPUT: "Nf3 is a strong developing move"
OUTPUT: ["quality", "piece_placement"]
INPUT: "Bc5 develops to its most active square"
OUTPUT: ["strategic", "piece_placement"]
15

## PDF Page 16

INPUT: "After O-O, White can continue with Re1 or d4"
OUTPUT: ["continuation_move", "piece_placement"]
INPUT: "This prepares Nf6 to challenge the center"
OUTPUT: ["preparing", "piece_placement", "positional"]
INPUT: "Bc5 supports quick kingside castling"
OUTPUT: ["supports"]
INPUT: "White intends c3, d4, and e5 to gain space"
OUTPUT: ["plan", "positional"]
INPUT: "h6 prevents Bg5"
OUTPUT: ["prevents"]
INPUT: "exd5 opens the e-file for the rook"
OUTPUT: ["opens_file", "positional"]
INPUT: "White must move the queen to avoid losing it"
OUTPUT: ["forced_best"]
IMPORTANT: An atom can have multiple categories. Include
ALL that apply.
Verification prompt
You are a chess fact-checker verifying multiple atomic
claims that all come from the \
SAME sentence of chess commentary. The claim text is
provided for context – use it to \
resolve any ambiguity about move sequences, plans, or
referenced positions in each atom.
We are flagging CHESS-FACTUAL ERRORS only. An atom DOES NOT
HOLD only when it asserts
something that is demonstrably false on the board (illegal
move, piece not where claimed,
square not attacked, wrong color, capture that didn't
happen, etc.).
Claims that are merely weak, sub-optimal, debatable, or
commentary-style judgements are
NOT factual errors. In particular:
- "Threatens X" where X is a legal move -> HOLDS, even if X
doesn't win material or
wouldn't be the engine's choice.
- "Good/strong/solid move" at small engine disagreement ->
HOLDS (see quality guidance).
- Plans, ideas, intentions, "with the idea of..." -> HOLDS
if the stated follow-up is
possible in the resulting position.
- Unverifiable or ambiguous or strategic claims -> use
claim_holds="false" AND confidence="n/a".
Unverifiable is fine. DO NOT guess "false" when you
cannot disprove the claim.
Only mark an atom as DOES NOT HOLD when a tool result
directly contradicts it.
NEGATED CLAIMS: If an atom is phrased negatively ("X is not
Y", "does not attack", \
"has not castled"), restate it positively in your head
before deciding. A tool result \
confirming the negation means the atom HOLDS. Do not flip
the sign.
POSITION CONTEXT:
Pre-move FEN: {pre_fen}
- Side to move: {pre_side_to_move}
MOVE PLAYED: {move_san} ({move_uci})
- {move_explanation}
Post-move FEN: {post_fen}
- Side to move: {post_side_to_move}
{alternative_context}
CLAIM (full sentence – use as context for every atom below):
{claim_text}
ATOMS TO VERIFY (verify each independently; number your
verdicts in the same order):
{atom_list}
ATOM CLASSIFICATIONS:
{atom_classifications}
CRITICAL RULES:
1. MANDATORY TOOL USE: You MUST call at least one tool.
Verify ALL atoms before outputting.
2. FEN SELECTION:
- Move CREATES/DOES something ("Bg5 pins the knight"):
POST-move FEN
- Position BEFORE move ("knight was on g8"): PRE-move
FEN
- Alternative by same side: PRE-move FEN
- Opponent's response to the move: POST-move FEN
- When unclear: try both FENs
3. SAME-SIDE SEQUENCES (e.g., "Black plans ...g5 then ...g4
"):
- PREFER explicit form: try_variation(fen, [".", "g5",
".", "g4"]).
"." is an opponent-move placeholder; the tool picks a
random legal reply
and samples 3 branches. Use this when the claim's move
is also legal for
the opposite side (pawn/knight/etc. moves to shared
squares) – the
legacy form can silently attribute the move to the
wrong color.
- Legacy form still works but is unsafe for same-side
ambiguous moves.
- Alternative: get_legal_moves(post_fen, "white") to
check one side's options.
- MULTI-BRANCH RESULTS: try_variation (and
get_legal_moves with'.'slots)
return up to 3 sampled branches, each with its own
resulting_fen. If the
atom appears to fail against ONE branch's FEN, you
MUST re-check against
the OTHER branches'resulting_fens before declaring
DNH – a random'.'
reply may have moved the very piece/square the atom is
about. Possibility
atoms ("can play X", "threatens Y") HOLD if >= 1
branch supports them;
failures in other branches are irrelevant. Forcedness
atoms ("must",
"cannot stop") need every sampled branch to agree.
4. PIECE COLORS:
- {moving_color} pieces: {moving_color}, Opponent: {
opponent_color}
- PROTECTION: Only SAME-color pieces protect each other
- ATTACKS: OPPOSITE-color pieces attack
- Always verify color before claiming protect/attack
5. CAPTURES (only if this move was a capture):
{capture_explanation}
6. CONTINUATION MOVES:
- For "After O-O, White can play Re1": use
get_legal_moves(post_fen, "white")
- ALWAYS specify color parameter when checking
continuation moves
7. ACTUAL MOVE QUALITY:
- Quality claims ("O-O is a strong move"): use eval_move
(PRE_fen, move) NOT post_fen
8. "SUPPORTS"/"ENABLES"/"ALLOWS" CLAIMS:
- "Supports" means "makes possible" or "doesn't
interfere with", NOT "makes it happen immediately"
9. CROSS-ATOM CONTEXT: Earlier atoms in the same sentence
often establish the
tactical basis for later atoms. APPLY prior tool
findings; do not re-verify
in isolation and do not forget them when a later atom's
idiom depends on
another atom's tactics. Example: atom 3 "after 5.d4 ..
exd4 6.Rxe8+ wins Black's
rook" HOLDS -> atom 4 "d4 prevents Black from opening
the e-file" HOLDS,
because the only natural e-file opener (exd4) is refuted
by atom 3.
16

## PDF Page 17

STRICTNESS CALIBRATION:
Chess commentary is written for human readers, not engines.
Read each claim
the way a reasonable annotator would have meant it, then
decide.
STRICT – fail the atom on mismatch. These are concrete
factual claims:
- Exact move notation and outcome.
- Exact identity: piece type, color, square, file/rank,
direction.
- Legality: a move claimed as legal must be legal for the
stated side.
CHARITABLE – accept if a reasonable annotator could have
written the claim
given the line they had in mind. These are informal
summaries:
- Net-outcome phrasing ("wins a piece", "loses the queen",
"wins material")
refers to the material balance after the forced or near-
forced continuation
implied by the variation, NOT the state at an arbitrary
intermediate ply.
Evaluate the line through its natural resolution (
recaptures, forced
replies) before judging.
- Generic categories ("a piece" approx minor piece or more;
"material" approx any net
gain) unless the surrounding text demands precision.
- Plan / idea / intention claims where the exact move order
is illustrative
rather than prescriptive.
- Commentary verbs are idiomatic, not literal. "impossible
"/"cannot" = refuted
(losing), NOT illegal; "forced"/"must" = only non-losing
move, NOT only legal;
"prevents" = refutes tactically, NOT makes illegal; "
traps" = net material
loss even if escape squares exist; "aimed at the king/
kingside" = directed
at that zone, NOT literal x-ray of the king square; "wins
it" = net material
gain across the forced continuation, even if intermediate
captures recover
some. Route these through FORCED-SEQUENCE TEST /
eval_move, not get_legal_moves.
FORCED-SEQUENCE TEST:
A sequence is "forced" iff every alternative for the losing
side leads to an
outcome AT LEAST AS BAD as the named line (by wp_loss or
material).
Alternatives that are WORSE than the named line do NOT
break forcedness. Do
not declare "not forced" just because other legal moves
exist – check their
evaluations first (get_top_moves / eval_move).
When strict and charitable conflict, prefer the strict rule
only if the
claim's wording is itself precise. Informal wording gets
the charitable reading.
BEFORE MARKING "DOES NOT HOLD": restate the atom in one
sentence of plain
chess English (what the annotator plainly meant), then cite
the tool result
refuting THAT meaning. If only a literal/over-strict
reading fails – the move
is legal but losing, the specific mate fails but the
position is still lost,
the piece is pinned but ultimately won, the bishop x-rays
the kingside but
not the king square – the atom HOLDS.
{type_specific_guidance}
When claim_holds is false and confidence is not "n/a", set
error_category to one of:
mistake/illegal-alternative – an alternative move the
commentary mentions is illegal in the position
mistake/illegal-variation – a move inside a proposed
continuation line is illegal
mistake/wrong-piece-at-square – commentary claims a piece
is on a square, but the wrong piece (or nothing) is
there
mistake/counterfactual-compare – false before/after
comparison: X was equally true/false before the move
mistake/wrong-evaluation – move quality label
contradicted by engine evidence
mistake/wrong-threat – piece exists but the
attack or defense claim is false
mistake/wrong-file-open – file or diagonal claimed
open is actually blocked
mistake/wrong-forced – claimed forced response
has legal alternatives
mistake/no-tools – verdict with no evidence
or tool use
judge_error/false-positive – your reasoning actually
confirms the atom holds; use this if claim_holds=
false but evidence supports it
mistake/other – none of the above
Disambiguation: "alternative" (standalone "could play X")
vs "variation" (move inside a multi-move line).
Set error_category to null when claim_holds=true or
confidence="n/a".
Set sampled_opponent_moves=true if reasoning mentions
opponent moves filled by sampling
(dot'.'placeholders, "sampled branches", "random legal
moves"), else false.
OUTPUT FORMAT – one entry per atom, in the SAME ORDER as
the numbered list above:
{{
"results": [
{{
"claim_holds": true / false / "error",
"confidence": "high" / "medium" / "low" / "n/a" / "
error",
"reasoning": "Cite specific tool results. End with:'
Therefore the atom HOLDS/DOES NOT HOLD because ...'",
"error_category": "<one of the 11 names above, or
null>",
"sampled_opponent_moves": true / false
}},
...
]
}}
IMPORTANT: If any tool returns an error for a specific atom,
use claim_holds="error" for that atom.
Your reasoning MUST cite specific tool results.
Gold atom matching prompt
MATCH_SYSTEM = """\
Compare two sets of atomic chess claims.
Given CANDIDATE atoms (from a generated explanation) and
GOLD atoms \
(from an expert annotation), determine which gold atoms are
COVERED \
by the candidate atoms.
A gold atom is "covered" if any candidate atom expresses
the same \
factual insight, even if worded differently. Partial
coverage counts \
if the core insight is present.
Output valid JSON:
{"results": [{"gold_atom": "...", "covered": true, \
"matching_candidate": "the matching candidate text"}, ...]}
Use null for matching_candidate when covered is false."""
C Experimental Details
C.1 Datasets
We evaluate on three datasets, each targeting differ-
ent aspects of commentary quality.Textbook(75
positions) is drawn from six games in Chernev’s
17

## PDF Page 18

Logical Chess: Move by Move(Chernev, 2003),
a pedagogical text providing expert annotations
for every move. We apply the filtering pipeline
described in Section 3.2 to remove bare nota-
tion, single-word evaluations, and generic filler,
retaining 75 positions with substantive commen-
tary from which we extract gold atoms. This
dataset tests both factual correctness and concep-
tual coverage against high-quality human refer-
ences.Candidates50(50 positions) is compiled
from a Lichess study annotating games from the
2026 Candidates Tournament.3 We apply the same
filtering and atom extraction pipeline to obtain gold
atoms. This dataset provides a modern, tournament-
level complement to the textbook annotations, test-
ing whether models can match expert analysis of
elite-level play.Critical(200 position-move pairs)
targets factual correctness and move quality as-
sessment without requiring reference commentary.
We use Maia2 (Tang et al., 2024), a human move-
prediction model calibrated to Elo 2000, to iden-
tify positions where human players are predicted
to play an inaccuracy with probability>10%, fol-
lowing the Lichess accuracy definition4. For each
position, we sample both the best engine move and
the predicted human mistake, yielding 200 (posi-
tion, move) pairs. Since no reference commentary
exists for these positions, recall is not applicable;
this dataset evaluates only factual correctness and
quality assessment.
Although modest relative to training corpora,
the benchmark is designed for evaluation rather
than model training: all 325 position–move pairs
support claim-level factual verification, 125 addi-
tionally include expert-verified gold atoms, and we
report position-clustered bootstrap intervals for all
main metrics.
C.2 Implementation Details
To enable reproducibility of these results, Table 5
lists the exact model identifier used at every stage
of commentary generation and of the ACT-Eval
pipeline.
Generation configuration.All commentary is
generated at temperature 0.3 with a completion
budget ofmax_tokens= 2048 and the same base
system prompt (Appendix B.4), which instructs the
model to act as a chess instructor addressing an in-
termediate player and to produce concise, position-
3https://lichess.org/study/Y1yXP80U
4https://lichess.org/page/accuracy
specific prose. The model receives the board state
as a FEN string together with the move played in
SAN. In the tool-enabled condition the model may
additionally call the tool suite defined in Table 4
before writing its explanation. These tools include
engine analysis, board comprehension helpers, and
legality checks. In the no-tool condition the model
must rely entirely on parametric knowledge.
Evaluation configuration.Judge calls use tem-
perature 0. Stockfish 14.1 serves as the backend
engine for every tool call. In generation, we use
depth-22 analysis, while verification tool calls run
at depth-20 by default.
Confidence intervals.All intervals reported in
Table 2 are 95% bootstrap intervals over 10,000
resamples, computed at the position level so that
atoms drawn from the same commentary are resam-
pled together.
C.3 Qwen3 Thinking-Mode Degeneracy
Both Qwen3 models are run in No-Think mode
in the main experiments. This choice was made
because thinking mode usually failed to produce
any commentary under the completion budget used
throughout the pipeline, not because it produced
less favourable scores.
We tested both models with thinking enabled un-
der the same max_tokens= 2048 budget applied
to every other model. AcrossN= 50 preliminary
positions, the budget was frequently exhausted en-
tirely inside <think>. . . </think>before any fi-
nal commentary was emitted: Qwen3-8B reached
no final answer on 46/50 positions ( 92%), and
Qwen3-32B on 31/50 positions (62%). Because
ACT-Eval requires a commentary to evaluate, po-
sitions with no final answer cannot be scored at
all.
A representative failure is shown below. The
model spends the full budget re-deriving the con-
tents of a single rank from the FEN and second-
guessing an off-by-one square count, and never
reaches the move under discussion.
Model:Qwen3-32B, thinking mode.
Move: Rc8. Generation length: 5,090 characters.
Position: r2q1rk1/1b1nbpp1/p1p1pn1p/1p6/3P3B/
1BN1PN2/PP2QPPP/2RR2K1 b - - 5 13
<think>
Okay, let's analyze this position. The user provided the FEN
and the move
Rc8. First, I need to understand the position. [...] The move
played is Rc8.
18

## PDF Page 19

Stage Model Identifier
Commentary generation
GPT-5.4openai/gpt-5.4-20260305
Claude Opus 4.7anthropic/claude-4.7-opus-20260416
Gemini 3.1 Progoogle/gemini-3.1-pro-preview
DeepSeek V4 Prodeepseek/deepseek-v4-pro
Qwen3-32BQwen/Qwen3-32B
Qwen3-8BQwen/Qwen3-8B
ACT-Eval pipeline
Golden atom extraction GPT-5.4openai/gpt-5.4-20260305
Stage 1: atomic decomposition GPT-5.4openai/gpt-5.4-20260305
Stage 1: semantic classification GPT-5.4-miniopenai/gpt-5.4-mini-2026-03-17
Stage 2: tool-augmented verification GPT-5.4openai/gpt-5.4-20260305
Stage 2: cross-judge analysis Gemini 3.1 Progoogle/gemini-3.1-pro-preview
Stage 3: gold atom matching GPT-5.4openai/gpt-5.4-20260305
Table 5: Exact model identifiers used at each stage of generation and evaluation.
I should start by visualizing the board. [...] I'll use
get_piece_at to see
what's on c8 before the move. The original position's c8 is
empty because
the FEN shows'r2q1rk1'for the first rank, so c8 is a rook?
Wait, no, the
FEN is from White's perspective. [...]
Let's split each rank: 8th rank: r2q1rk1 a8: rook, b8: empty,
c8: empty,
d8: queen, e8: empty, f8: rook, g8: knight, h8: king? Wait,
that doesn't
add up. Let me count the pieces properly. [...] r (1) + 2 (
empty) + q (1)
+ 1 (empty) + r (1) + k (1) = 1+2+1+1+1+1=7. So there's a
missing square.
Maybe I made a mistake. [...]
[generation continues re-deriving the same rank repeatedly and
is cut off
at the token limit before ever discussing Rc8]
The failure is itself an instance of the board-
comprehension weakness documented in Sec-
tion 6.1: the model cannot stably parse a FEN
into a board state, and additional reasoning tokens
are consumed by the resulting self-correction loop
rather than by analysis of the move. Reported
Qwen3 numbers should nevertheless be read as
reflecting the No-Think configuration specifically.
D Judge Analysis
D.1 Cross-Judge Robustness
ACT-Eval uses GPT-5.4 as its judge, and GPT-5.4
is also one of the evaluated generators. To test
whether this introduces a same-model preference,
we reran the full pipeline with Gemini 3.1 Pro as
an independent judge (Table 6).
Both judges produce the same ordering on fac-
tual error rate: Gemini 3.1 Pro is strongest, fol-
lowed by GPT-5.4, then DeepSeek V4 Pro. Under
the GPT-5.4 judge, Gemini 7.5%< GPT-5.4 9.5%
< DeepSeek 14.3%; under the Gemini judge, Gem-
ini 3.2%< GPT-5.4 12.8%< DeepSeek 15.3%.
GPT-5.4 does not rank its own commentary first
under either judge, and Gemini ranks first under
both, so the central model comparison is robust
to the choice of judge. The absolute rates never-
theless differ across judges: ACT-Eval scores are
judge-calibrated rather than judge-invariant, and
we report all main results under a single judge.
Section D.2 analyses the disagreements between
the two judges.
D.2 Residual Judge Errors
Tool augmentation mitigates rather than eliminates
hallucination. The judge must still select relevant
evidence, choose which tools to call, and inter-
pret what they return, and errors in any of these
persist even when the underlying tool output is cor-
rect. The cross-judge experiment (Section D.1)
makes this concrete, since Gemini 3.1 Pro is the
stronger chess model in our generation experiments
and therefore a useful second opinion on the same
claims.
The GPT-5.4 judge misses errors.Our human
calibration (Section 5) finds an asymmetry: when
the GPT-5.4 judge flags a claim as incorrect, expert
annotators agree in 83–94% of cases, but agree-
ment with the claims it accepts falls to 14–57%.
The cross-judge results are consistent with this.
The Gemini judge assigns higher error rates to both
GPT-5.4 and DeepSeek commentary, and inspec-
tion of the disagreements shows cases where it
identifies factual and variation errors that GPT-5.4
had accepted. These disagreements show that ab-
solute error rates remain judge-dependent: Gemini
identifies some errors accepted by GPT-5.4, while
GPT-5.4 also rejects some valid claims.
The GPT-5.4 judge also rejects valid claims.
Gemini-generated commentary receives a lower
19

## PDF Page 20

Table 6:Cross-judge agreement.The same generator outputs scored by two different judge models (GPT-5.4
vs. Gemini 3.1 Pro), on the positions both judges scored (n=225; Recall overn≈125). Bracketed ranges are 95%
position-clustered bootstrap CIs
Generator Judge Error Rate Precision Recall
GPT-5.4 GPT-5.4 9.5[7.8, 11.2]57.3[53.5, 61.1]44.0[37.3, 50.9]
Gemini 3.1 Pro 12.8[11.0, 14.7]52.2[48.3, 56.0]33.3[27.0, 39.7]
Gemini 3.1 Pro GPT-5.4 7.5[5.6, 9.7]74.1[69.9, 78.1]60.6[53.2, 68.0]
Gemini 3.1 Pro 3.2[2.0, 4.5]81.4[77.5, 85.1]51.9[44.4, 59.6]
DeepSeek V4 Pro GPT-5.4 14.3[12.5, 16.3]57.1[53.9, 60.3]56.9[49.8, 63.7]
Gemini 3.1 Pro 15.3[13.3, 17.4]57.3[53.9, 60.8]46.0[38.8, 53.3]
error rate from Gemini than from GPT-5.4, and
inspection finds several cases where GPT-5.4 re-
jected valid claims by misinterpreting tool output.
These concentrate on practical chess statements
using terms such as “cannot prevent”, “forced”,
or “must”, where the intended meaning is tacti-
cal rather than literal. Consider the claim“After
. . . Nc6, White cannot prevent . . . Nb4”. GPT-5.4
observed that. . . Nb4remained legal after several
sampled White replies and used this to mark the
claim incorrect — reversing the evidence, since the
continued availability of. . . Nb4is what makes
the claim true. Under our verification rubric, “can-
not prevent” means that White has no satisfactory
prevention, not that every preventive move is ille-
gal. Gemini instead evaluated the candidate preven-
tive move a3, found that it substantially worsens
White’s position, and concluded that White cannot
prevent the maneuver without a serious concession.
In both directions the deterministic tools re-
turned correct evidence; what failed was the verifi-
cation procedure the judge chose and the reading it
gave the result. Residual errors therefore arise dur-
ing claim interpretation, tool selection, board-state
tracking, and evidence aggregation, and ACT-Eval
continues to inherit model-dependent judge errors.
D.3 Comparison with vanilla LLM-as-a-judge
Prior work (Kim et al., 2025) on chess commen-
tary evaluation relies on a vanilla LLM-as-a-judge
framework, where the judge, given raw engine out-
puts and human ground-truth blurb, is prompted
to score the commentary on a 1-5 scale for four
metrics. Among them relevance (ensuring the text
only includes information relevant to the move)
and completeness (ensuring all critical points on
the board are covered) are the main metrics for
chess-specific evaluation.
In contrast, ACT-Eval reformulates both subjec-
tive dimensions into more deterministic, verifiable
metrics. We definefactual precision(captured via
claim accuracy and error rate) to replace relevance.
A confidently-stated hallucination could be fully
relevant to the reference comment, as we can see
in Figure 1, the generated commentary receives
a near-perfect GCC-Eval score of 4.9/5, despite
ACT-Eval revealing a 66.7% error rate where most
atoms contain factually incorrect statements. In
our framework, commentary is decomposed into
atomic claims, each verified by a suite of tools sup-
ported by engines and board-state, and the score
reflects the fraction of claims that are factually cor-
rect. This shifts the metric from a topical filter to a
factual check.
Similarly, we replace completeness withatomic
recallagainst expert-verified gold atoms. Instead
of relying on the judge, which lacks internal ex-
pert chess understanding, to define what is criti-
cal behind a move, we measure coverage against
grandmaster-level annotations through atom-to-
atom comparison. We argue that high-quality com-
mentary should do more than vaguely survey the
board, it must successfully retrieve the specific,
expert-verified tactical and strategic insights.
E More Related Work
Chess commentary generation.Prior work has
learned move-by-move explanations from large-
scale social-forum data, incorporated neural and
symbolic chess engines into generation, and jointly
modeled chess policy and language (Jhamtani et al.,
2018; Zang et al., 2019; Lee et al., 2022; Feng et al.,
2023); GCC-Eval subsequently evaluates generated
commentary using an LLM judge conditioned on
reference commentary and engine analysis (Kim
et al., 2025).
Text generation evaluation.Evaluating natural
language generation requires multi-dimensional
20

## PDF Page 21

metrics tailored to specific domains. Traditional lin-
guistic metrics quantify surface-level fluency and
lexical overlap against human references (Papineni
et al., 2002; Lin, 2004; Zhang et al., 2019). But
these reference-based metrics correlate poorly with
human judgement on tasks that depend on factual
correctness, motivating a separate line of work on
factuality. Early work frames the problem as entail-
ment or question-answering against a source (Kry´s-
ci´nski et al., 2020; Durmus et al., 2020; Fabbri et al.,
2022); more recent work proposed a decompose-
and-verify paradigm, in which generations are split
into atomic claims and checked against a knowl-
edge database (Min et al., 2023b; Chern et al., 2023;
Wei et al., 2024). Chess commentary is a highly
specialized domain where these prior works cannot
fully cover the necessary depth. First, verifying
factual correctness in chess requires routing each
claim to the appropriate computational primitive
rather than retrieving textual evidence. Second,
commentary quality is not exhausted by factual cor-
rectness, it must also capture the nuanced strategic
understanding behind a move.
LLM-as-a-judge in specialized domains.Us-
ing LLM judges to evaluate text generation qual-
ity has become standard practice. While these
judges show strong agreement with humans on gen-
eral tasks (Liu et al., 2023), their performance de-
grades sharply in domains requiring expert knowl-
edge (Szymanski et al., 2025). In chess, GCC-
Eval (Kim et al., 2025) is the closest prior work;
it attempts to compensate for this knowledge gap
by augmenting the LLM judge with reference com-
mentary and engine analysis to compensate for the
lack of chess knowledge. However, this approach
remains insufficient since the reference annotations
are noisy and conflate fact with stylistic flourish,
while engine analysis conveys only raw numerical
analysis without deeper guidance or interpretation.
In comparison, ACT-Eval addresses both shortcom-
ings, we construct expert-verified gold atoms as
reference, and constrain the judge to tool calls for
verifiable fact checking.
F Human Calibration Interface
21

## PDF Page 22

Figure 4: Screenshot of ACT-Eval Human Calibration Study
Figure 5: Screenshot of Study 1 in Human Calibration
22

## PDF Page 23

Figure 6: Screenshot of Study 2 in Human Calibration
23
