# \ref{sec:results}. Results and Discussion

本章では，結果を3つに分けて示し，考察する．\ref{sec:comparison}節では，TRACE をベースラインおよび LLM と比較する．\ref{sec:factors}節では，向上をもたらす特徴量を特定し，TRACE がベースラインを上回る理由を説明する．\ref{sec:errors}節では，誤りを分析し，TRACE が完全な検索に届かない理由と，LLM を上回る理由を説明する．

## \ref{sec:comparison} 全体比較およびLLMとの比較

TRACE は，両 Setting の全10分割において，Recall@20 でベースラインと2つの LLM を上回った．

### \ref{sec:overall} ベースラインとの比較

表\ref{tab:overall}と図\ref{fig:comparison}に，TRACE と古典的検索のベースラインの比較を示す．$N_1 = \NOne$ のとき，第1段階は，全10分割において，すべてのテスト用ケースのすべての正解数式を候補に含めた．TRACE は，すべての指標，両 Setting，全10分割においてベースラインを上回った．静的再ランキングは，Setting A で Recall@20 を\RecABase{}から\RecAProp{}（$\DiffRecAPropBase$）に，MAP を\MapABase{}から\MapAProp{}（$\DiffMapAPropBase$）に向上させ，Setting B で Recall@20 を\RecBBase{}から\RecBProp{}（$\DiffRecBPropBase$）に，MAP を\MapBBase{}から\MapBProp{}（$\DiffMapBPropBase$）に向上させた．学習型貪欲法は，MAP をさらに\MapAGreedy{}と\MapBGreedy{}に向上させた（\ref{sec:greedyresults}節）．BM25 と E5 を用いたベースラインのバリアントは，TF-IDF のベースラインを上回らなかった．その Recall@20 は，Setting A で\RecABm{}と\RecAEFive{}，Setting B で\RecBBm{}と\RecBEFive{}である．TRACE は，これらのバリアントも，すべての指標で全10分割において上回った（付録\ref{app:weights}）．

| Setting | 手法 | Recall@20 | MAP | R-Precision |
|:-----|:---------------|:---------|:---------|:---------|
| A | ベースライン | \RecABase{} ± \RecABaseSD{} | \MapABase{} ± \MapABaseSD{} | \RPrecABase{} ± \RPrecABaseSD{} |
| A | TRACE（静的再ランキング） | \RecAProp{} ± \RecAPropSD{} | \MapAProp{} ± \MapAPropSD{} | \RPrecAProp{} ± \RPrecAPropSD{} |
| A | TRACE（学習型貪欲法） | \RecAGreedy{} ± \RecAGreedySD{} | \MapAGreedy{} ± \MapAGreedySD{} | \RPrecAGreedy{} ± \RPrecAGreedySD{} |
| B | ベースライン | \RecBBase{} ± \RecBBaseSD{} | \MapBBase{} ± \MapBBaseSD{} | \RPrecBBase{} ± \RPrecBBaseSD{} |
| B | TRACE（静的再ランキング） | \RecBProp{} ± \RecBPropSD{} | \MapBProp{} ± \MapBPropSD{} | \RPrecBProp{} ± \RPrecBPropSD{} |
| B | TRACE（学習型貪欲法） | \RecBGreedy{} ± \RecBGreedySD{} | \MapBGreedy{} ± \MapBGreedySD{} | \RPrecBGreedy{} ± \RPrecBGreedySD{} |

: 表\ref{tab:overall}　全体比較（10通りの層化分割の平均 ± 標準偏差）．Setting A は全評価ケース，Setting B は合成ケースだけを用いる．ベースラインは，TF-IDF のテキスト類似度と I/O Jaccard の重み付き和でデータベース全体を順位付けし，その重みは各分割の検証用ケースで選んだ．

![図\ref{fig:comparison}　Setting A と Setting B における，古典的検索のベースライン，TRACE（静的再ランキング），TRACE（学習型貪欲法）の (a) Recall@20 と (b) MAP．箱は10通りの層化分割を，点は個々の分割を示す．](figures/fig_method_comparison.png){width=100%}

### \ref{sec:bycharacteristics} ケースの特性別の性能

図\ref{fig:characteristic}に，ベースラインとの比較を，Setting A の正解数式の数別と入力変数の数別に示す．値は，10分割のテスト用ケース（異なるケース\NDistinctA{}件の延べ\NRecordsA{}件）をまとめて集計した．正解数式が1つのケースでは，両手法とも Recall@20 が\RecKOneProp{}であり，MAP もほぼ同じである（静的再ランキングが\MapKOneProp{}，ベースラインが\MapKOneBase{}）．正解数式が2つ以上になると，差は正解数式の数とともに広がる．Recall@20 の差は，2式で $\DiffRecKTwo$，5式で $\DiffRecKFive$，10式で $\DiffRecKTen$ である．入力変数の数別では，Recall@20 の差は，5個以下の $\DiffRecInLow$ から，21個以上の $\DiffRecInHigh$ に広がる．

![図\ref{fig:characteristic}　Setting A における，ベースラインと TRACE の Recall@20（a, b）と MAP（c, d）．正解数式の数別（a, c）と入力変数の数別（b, d）に示す．各点は10分割のテスト用ケースをまとめた値であり，エラーバーはない．全体の値の分割間のばらつきは，図\ref{fig:comparison}に示す．](figures/fig_characteristic.png){width=85%}

### \ref{sec:greedyresults} 逐次選択

静的再ランキング，推論時貪欲法，学習型貪欲法（\ref{sec:seq}節）を，同じ10分割で比較した（表\ref{tab:greedy}．分割間のばらつきは図\ref{fig:greedy}に示す）．Recall@20 は，Setting A で\RecAProp{}から\RecAGreedy{}，Setting B で\RecBProp{}から\RecBGreedy{}へと，わずかに上がるだけである．上位20式が，すでにほぼすべての正解数式を含むからである．3つの方法の違いは，上位20式の中での数式の並べ方にある．推論時貪欲法は，MAP で静的再ランキングを，Setting A で $\DiffMapAInferProp$，Setting B で $\DiffMapBInferProp$ 上回った（どちらも全10分割）．学習型貪欲法による上乗せは小さく，Setting A で $\DiffMapAGreedyInfer$（10分割中\WinsMapAGreedyInfer{}分割），Setting B で $\DiffMapBGreedyInfer$（10分割中\WinsMapBGreedyInfer{}分割）である．差は，正解数式が8つ以上のケースで大きくなる．このようなテスト用ケースは，10分割の延べで，Setting A に\NRecEightA{}件，Setting B に\NRecEightB{}件ある．これらのケースでは，学習型貪欲法は静的再ランキングを，MAP で $\DiffMapAEight$ と $\DiffMapBEight$，R-Precision で $\DiffRPrecAEight$ と $\DiffRPrecBEight$ 上回り（いずれも全10分割），Recall@20 で $\DiffRecAEight$ と $\DiffRecBEight$ 上回った（10分割中\WinsRecAEight{}分割と\WinsRecBEight{}分割）．このように，逐次選択は，それを導入する動機であった，正解数式の多いケースで効果がある．

| Setting | 指標 | 静的再ランキング | 推論時貪欲法 | 学習型貪欲法 |
|:-----|:-------------------|:--------|:--------|:--------|
| A | Recall@20 | \RecAProp{} | \RecAInfer{} | \RecAGreedy{} |
| A | MAP | \MapAProp{} | \MapAInfer{} | \MapAGreedy{} |
| A | R-Precision | \RPrecAProp{} | \RPrecAInfer{} | \RPrecAGreedy{} |
| A | MAP（正解数式が8つ以上） | \MapAEightProp{} | \MapAEightInfer{} | \MapAEightGreedy{} |
| B | Recall@20 | \RecBProp{} | \RecBInfer{} | \RecBGreedy{} |
| B | MAP | \MapBProp{} | \MapBInfer{} | \MapBGreedy{} |
| B | R-Precision | \RPrecBProp{} | \RPrecBInfer{} | \RPrecBGreedy{} |
| B | MAP（正解数式が8つ以上） | \MapBEightProp{} | \MapBEightInfer{} | \MapBEightGreedy{} |

: 表\ref{tab:greedy}　TRACE の3つの選択方法（10通りの層化分割の平均）．「正解数式が8つ以上」の行は，正解数式が8つ以上のケースだけで平均した値である．

![図\ref{fig:greedy}　3つの選択方法の MAP．(a) Setting A，(b) Setting B．全ケースと，正解数式が8つ以上のケースについて示す．箱は10分割を示す．](figures/fig_greedy_3way.png){width=100%}

学習型貪欲法は，teacher forcing で学習する．すなわち，訓練時の参照集合は正解数式から成るが，推論時の参照集合は MLP 自身が選んだ数式から成り，誤った数式を含みうる．この違いが，学習による上乗せが推論時貪欲法に対して小さい理由である可能性がある．また，訓練では，正解数式を，第1段階の順位という1つの決まった順序で加える．ほかの順序（たとえば，数式が互いの変数を決めていく順序）とは比較していない．訓練時と推論時の違いを埋める方法（たとえば，訓練時に，参照集合の正解数式の一部を MLP 自身が選んだ数式に置き換える方法）とも比較していない．

### \ref{sec:llmresults} LLM との比較

表\ref{tab:llm}に，静的再ランキングおよびベースラインと，2つの LLM の比較を示す．Setting A の Recall@20 は，TRACE が\RecAProp{}，Claude Opus 5.5 が\RecAOpus{}，Claude Haiku 5.5 が\RecAHaiku{}であった．TRACE は，両 Setting の全10分割において，Recall@20 と MAP@20 で2つの LLM を上回った．Setting A における Opus 5.5 との差は，平均で Recall@20 が\GapRecAOpusProp{}，MAP@20 が\GapMapTwAOpusProp{}である．Opus 5.5 は，両 Setting の全10分割において，両指標でベースラインを上回った．その差は，Setting A で Recall@20 が\GapRecAOpusBase{}，MAP@20 が\GapMapTwAOpusBase{}，Setting B で\GapRecBOpusBase{}と\GapMapTwBOpusBase{}である．Haiku 5.5 は，全10分割において，両指標でベースラインを下回った．

| 手法 | Setting A：Recall@20 | Setting A：MAP@20 | Setting B：Recall@20 | Setting B：MAP@20 |
|:------------------------------|:------------------|:------------------|:------------------|:------------------|
| ベースライン | \RecABase{} ± \RecABaseSD{} | \MapTwABase{} ± \MapTwABaseSD{} | \RecBBase{} ± \RecBBaseSD{} | \MapTwBBase{} ± \MapTwBBaseSD{} |
| TRACE（静的再ランキング） | \RecAProp{} ± \RecAPropSD{} | \MapTwAProp{} ± \MapTwAPropSD{} | \RecBProp{} ± \RecBPropSD{} | \MapTwBProp{} ± \MapTwBPropSD{} |
| Claude Opus 5.5 | \RecAOpus{} ± \RecAOpusSD{} | \MapTwAOpus{} ± \MapTwAOpusSD{} | \RecBOpus{} ± \RecBOpusSD{} | \MapTwBOpus{} ± \MapTwBOpusSD{} |
| Claude Haiku 5.5 | \RecAHaiku{} ± \RecAHaikuSD{} | \MapTwAHaiku{} ± \MapTwAHaikuSD{} | \RecBHaiku{} ± \RecBHaikuSD{} | \MapTwBHaiku{} ± \MapTwBHaikuSD{} |

: 表\ref{tab:llm}　LLM との比較（10通りの層化分割の平均 ± 標準偏差）．LLM は各ケースに3回回答し，ケースの値は3回の回答の平均とした．

Setting A のテスト用ケースのうち，訓練用ケースと正解数式を共有しないケース（\ref{sec:split}節）では，TRACE は Recall@20 が\RecANoShareProp{}，MAP@20 が\MapTwANoShareProp{}であり，全10分割においてベースラインと2つの LLM を上回った（付録\ref{app:overlap}）．なお，テスト用ケースと数式を共有する訓練用ケースを除いて再ランキングのモデルを学習し直すことは，行っていない．

表\ref{tab:llmkind}に，Setting A をファミリー別に分けた結果を示す．1つの分割のテスト用ケースは，Single-source が\NTestSingleMin{}件から\NTestSingleMax{}件，Cross-source が\NTestCrossMin{}件から\NTestCrossMax{}件，合成が\NTestSynthMin{}件から\NTestSynthMax{}件である．どのファミリーでも，Opus 5.5 は TRACE を下回った．差は Single-source ケースで最も小さく（Recall@20 で\LeadRecSingle{}，MAP@20 で\LeadMapTwSingle{}），Cross-source ケース（\LeadRecCross{}と\LeadMapTwCross{}）と合成ケース（\LeadRecSynth{}と\LeadMapTwSynth{}）で大きかった．ベースラインと比べると，Opus 5.5 は，合成ケースでは両指標で上回り，Single-source ケースでは両指標で下回り，Cross-source ケースでは MAP@20 で上回ったが Recall@20 で下回った．Haiku 5.5 は，どのファミリーでもベースラインを下回り，Cross-source ケースの Recall@20 は\RecCrossHaiku{}であった．

| 手法 | Single-source：Recall@20 | Single-source：MAP@20 | Cross-source：Recall@20 | Cross-source：MAP@20 | 合成：Recall@20 | 合成：MAP@20 |
|:------------|:----------|:----------|:----------|:----------|:----------|:----------|
| ベースライン | \RecSingleBase{} ± \RecSingleBaseSD{} | \MapTwSingleBase{} ± \MapTwSingleBaseSD{} | \RecCrossBase{} ± \RecCrossBaseSD{} | \MapTwCrossBase{} ± \MapTwCrossBaseSD{} | \RecSynthBase{} ± \RecSynthBaseSD{} | \MapTwSynthBase{} ± \MapTwSynthBaseSD{} |
| TRACE | \RecSingleProp{} ± \RecSinglePropSD{} | \MapTwSingleProp{} ± \MapTwSinglePropSD{} | \RecCrossProp{} ± \RecCrossPropSD{} | \MapTwCrossProp{} ± \MapTwCrossPropSD{} | \RecSynthProp{} ± \RecSynthPropSD{} | \MapTwSynthProp{} ± \MapTwSynthPropSD{} |
| Opus 5.5 | \RecSingleOpus{} ± \RecSingleOpusSD{} | \MapTwSingleOpus{} ± \MapTwSingleOpusSD{} | \RecCrossOpus{} ± \RecCrossOpusSD{} | \MapTwCrossOpus{} ± \MapTwCrossOpusSD{} | \RecSynthOpus{} ± \RecSynthOpusSD{} | \MapTwSynthOpus{} ± \MapTwSynthOpusSD{} |
| Haiku 5.5 | \RecSingleHaiku{} ± \RecSingleHaikuSD{} | \MapTwSingleHaiku{} ± \MapTwSingleHaikuSD{} | \RecCrossHaiku{} ± \RecCrossHaikuSD{} | \MapTwCrossHaiku{} ± \MapTwCrossHaikuSD{} | \RecSynthHaiku{} ± \RecSynthHaikuSD{} | \MapTwSynthHaiku{} ± \MapTwSynthHaikuSD{} |

: 表\ref{tab:llmkind}　Setting A における，ファミリー別の LLM との比較（10通りの層化分割の平均 ± 標準偏差）．

表\ref{tab:byk}に，Setting A を正解数式の数別に分けた結果を示す．正解数式が1つのケースでは，TRACE とベースラインはすべての正解数式を見つけたが，Opus 5.5 の Recall@20 は\RecKOneOpus{}であった．Opus 5.5 は，正解数式が3つまでのケースではベースラインを下回り，4つ以上のケースでは上回った．TRACE と Opus 5.5 の差は，1式の\LeadRecKOneOpus{}から，7式から10式の\LeadRecKHighOpus{}に広がった．

| 正解数式の数 | テスト用ケース数 | ベースライン | TRACE | Opus 5.5 | Haiku 5.5 |
|:--------|:--------|:-------|:-------|:-------|:-------|
\rowsfrom{generated/tab_byk}

: 表\ref{tab:byk}　Setting A における，正解数式の数別の Recall@20．各行は，10分割のテスト用ケースをまとめた値である．LLM の値は，1つのケースに対する3回の回答の平均を用いた．

LLM の回答は，実行のたびに変わる．1つのケースの3回の実行における Recall@20 の標準偏差は，平均で Opus 5.5 が\RunSdOpus{}，Haiku 5.5 が\RunSdHaiku{}であり，3回の Recall@20 が同じであったケースは，それぞれ\RunSameOpus{}%と\RunSameHaiku{}%であった．ID の集合は，スコアよりも一致しなかった．2回の実行の間の Jaccard 係数は，平均で\JaccardOpus{}と\JaccardHaiku{}であり，3回とも同じリストを返したケースは\SameListOpus{}%と\SameListHaiku{}%であった．

回答は，指示した形式（20個の ID を，重複なく，すべてデータベースから選んで列挙する）に従わないこともあった．Opus 5.5 は，すべての呼び出しに回答し，\NCalls{}件の回答のうち\OpusAsInstructed{}件（\ShareOpusAsInstructed{}%）で指示に従った．\OpusUnderTwenty{}件は異なる ID が20個未満，\OpusOverTwenty{}件は20個超であり，\OpusRepeatedId{}件は同じ ID を繰り返し，\OpusInvalidId{}件はデータベースにない ID を含んでいた．Haiku 5.5 では，サービスの安全フィルタが\HaikuRefusals{}件（\ShareHaikuRefusals{}%）の呼び出しを停止した．これらは，正解数式を1つも含まない回答として採点した．指示に従った回答は\HaikuAsInstructed{}件（\ShareHaikuAsInstructed{}%）であり，\HaikuOverTwenty{}件は異なる ID が20個超，\HaikuUnderTwenty{}件は20個未満，\HaikuRepeatedId{}件は同じ ID を繰り返した．

\NCalls{}回の呼び出しの費用は，2026年11月時点の価格 \cite{AnthropicPricing} で，Opus 5.5 が\CostOpus{}米ドル，Haiku 5.5 が\CostHaiku{}米ドル，合計\CostTotal{}米ドルであった．このうち，呼び出しのたびに，キャッシュした（サービス側に保存した）データベースを読む費用が，それぞれ\ReadShareOpus{}%と\ReadShareHaiku{}%を占めた．

## \ref{sec:factors} 性能向上の要因分析

アブレーションと順列重要度によれば，ベースラインに対する向上の要因は，変数重複を読む特徴量にある．トピックの特徴量の寄与は小さい．

### \ref{sec:mechanism} アブレーション

同じ重み $(\WText, \WVar)$ のベースラインに対する静的再ランキングの向上（Setting A で Recall@20 が $\DiffRecATotal$，MAP が $\DiffMapATotal$）を分解する．そのために，再ランキングのモデルの特徴量を段階的に増やし，各段階で学習し直し，同じ10分割で評価した．

1.  重みの学習：第1段階の2つの項 $f_1$ と $f_2$ だけを読むモデルでは，Recall@20 は\RecASameW{}から\RecARTwo{}に，MAP は\MapASameW{}から\MapARTwo{}に変わる．このモデルがベースラインを上回ったのは，10分割のうち，Recall@20 で\WinsRecStepOne{}分割，MAP で\WinsMapStepOne{}分割だけである．2つの項の重みを学習し直しても，精度は向上しない．
2.  数式ごとの特徴量：ほかのクエリ–数式間特徴を加えると精度が向上し，その向上のほぼすべてを特異度 $f_6$ が担う．特異度だけを加えると，Recall@20 は\RecASpec{}（$\DiffRecSpec$）に，MAP は\MapASpec{}（$\DiffMapSpec$）に向上する．5個すべてを加えると，全10分割において，\RecARSeven{}（$\DiffRecStepTwo$）と\MapARSeven{}（$\DiffMapStepTwo$）に達する．この特徴量が決定的であるのは，ベンチマークの性質による．\NCases{}件のうち\NReqThreeTrivial{}件では，クエリが正解集合のすべての変数を列挙しているので（\ref{sec:cases}節），すべての正解数式の特異度が1になる．
3.  集合考慮特徴：3個を加えると，Recall@20 は\RecAProp{}（$\DiffRecStepThree$，10分割中\WinsRecStepThree{}分割）に，MAP は\MapAProp{}（$\DiffMapStepThree$，全\WinsMapStepThree{}分割）に向上する．Recall@20 は\RecARSeven{}の時点で向上の余地が小さいので，集合考慮特徴は，主に上位20式の中で正解数式の順位を押し上げる．

7個の特徴量に1個ずつ加えると，MAP は，相補性で $\DiffMapComp$，一貫性で $\DiffMapCoh$ 向上し（いずれも全10分割），ドメイン一致度で $\DiffMapDomAgree$ 向上する（10分割中\WinsMapDomAgree{}分割）．3個すべてを加えたときの向上は，相補性または一貫性を単独で加えたときとほぼ同じであり，この2つの効果は重なっている．集合考慮特徴による MAP の向上は，正解数式が1つのケースでは $\LiftMapKOne$ である．このケースには，候補と関係を持つほかの正解数式がない．正解数式が2つ以上のケースでは，どの数でも，全10分割において $\LiftMapKMin$ から $\LiftMapKMax$ である（図\ref{fig:mechanism}）．

![図\ref{fig:mechanism}　クエリ–数式間特徴7個を用いる再ランキングのモデルに，集合考慮特徴を1個ずつ，または3個すべて加えたときの MAP の向上（Setting A）．(a) 正解数式の数別，(b) 入力変数の数別．区間の区切りは，図\ref{fig:characteristic}と異なる．点は10分割における対応のある差の平均を，エラーバーはその分割間の標準偏差を示す．](figures/fig_mechanism.png){width=100%}

### \ref{sec:nullresult} 順列重要度と単一特徴の AUC

順列重要度（permutation feature importance）は，学習済みの再ランキングのモデルが各特徴量にどれだけ依存しているかを，学習し直さずに測る．10個の特徴量で学習したモデルを固定し，各テスト用ケースの候補の間で1つの特徴量の値を入れ替え，Recall@20 と MAP を測った．値は，\NPerm{}回の入れ替えの平均である（図\ref{fig:pfi}）．変数重複の6個の特徴量（$f_2$，$f_4$–$f_6$，$g_{\mathrm{Comp}}$，$g_{\mathrm{Coh}}$）を同時に入れ替えると，全10分割において，Recall@20 は\RecAProp{}から\PfiRecVar{}に，MAP は\MapAProp{}から\PfiMapVar{}に低下する．単独の特徴量では特異度の影響が最も大きく，特異度だけを入れ替えると，Recall@20 は\PfiRecSpec{}に低下する．トピックの4個の特徴量（$f_1$，$f_3$，$f_7$，$g_{\mathrm{Dom}}$）を同時に入れ替えても，Recall@20 は\PfiRecTopic{}，MAP は\PfiMapTopic{}にとどまる．低下の幅（\PfiDropRecTopic{}と\PfiDropMapTopic{}）は小さいが，全10分割において低下した．モデルを学習し直すアブレーションと，学習し直さない順列重要度の結果は一致する．すなわち，変数重複を読む特徴量が，精度の大部分を決める．

![図\ref{fig:pfi}　各ケースの候補の間で特徴量の値を入れ替えたあとの Recall@20（Setting A，静的再ランキング）．棒は10分割の平均を，エラーバーは低下量の分割間の標準偏差を，点線は入れ替える前の Recall@20 を示す．各グループの最初の濃い棒は，そのグループの特徴量をすべて同時に入れ替えた結果である．](figures/fig_pfi.png){width=70%}

10個の特徴量のうち4個は，トピックの近さを読む．テキスト類似度 $f_1$，潜在意味類似度 $f_3$，ドメイン一致 $f_7$，ドメイン一致度 $g_{\mathrm{Dom}}$ である．これらは，1つのモデルの数式は同じトピックに属するという妥当な期待に基づく．しかし，後の3個を1個ずつ加えても，Setting A の Recall@20 は向上しなかった．2個の特徴量のモデルに加えたときの Recall@20 の変化は，ドメイン一致で $\DiffRecDomMatch$（10分割中\WinsRecDomMatch{}分割で向上），潜在意味類似度で $\DiffRecLatent$（10分割中\WinsRecLatent{}分割で向上）であった．7個の特徴量のモデルにドメイン一致度を加えたときの Recall@20 の変化は，$\DiffRecDomAgree$（10分割中\WinsRecDomAgree{}分割で向上）であった．ただし，MAP は $\DiffMapDomAgree$ 向上した（\ref{sec:mechanism}節）．ドメインラベルを粗くしても，効果はなかった．表記の統一，100グループへのクラスタリング，40グループへのクラスタリングの3通りでラベルを統合したうえでドメイン一致を加えると，Recall@20 の変化は $\DiffRecMergeWorst$ から $\DiffRecMergeBest$ であった．

トピックの特徴量の寄与が小さいのは，変数重複の特徴量だけで，正解の候補と不正解の候補をほぼ分離できるからである．1つの特徴量だけで両者をどれだけ分離できるかを，ROC 曲線（receiver operating characteristic curve）の下の面積（area under the curve, AUC）で測った．各ケースの中で，正解数式と不正解の数式のすべての対を作り，正解数式のほうが特徴量の値が高い対の割合（同じ値の対は0.5と数える）を求め，ケースで平均した．不正解の数式は，データベース全体から取る場合と，候補から取る場合の2通りとした（表\ref{tab:auc}）．候補の中では，AUC は I/O Jaccard が\AucCandIoJac{}，特異度が\AucCandSpec{}であり，潜在意味類似度の\AucCandLatent{}とテキスト類似度の\AucCandText{}を上回る．トピックの特徴量も正解数式を分離するが，その程度は，モデルがすでに持っている特徴量より低い．

| 特徴量 | データベース全体 | 候補の中 |
|:------------------------|:--------------|:--------------|
| I/O Jaccard $f_2$ | \AucFullIoJac{} ± \AucFullIoJacSE{} | \AucCandIoJac{} ± \AucCandIoJacSE{} |
| 特異度 $f_6$ | \AucFullSpec{} ± \AucFullSpecSE{} | \AucCandSpec{} ± \AucCandSpecSE{} |
| 潜在意味類似度 $f_3$ | \AucFullLatent{} ± \AucFullLatentSE{} | \AucCandLatent{} ± \AucCandLatentSE{} |
| テキスト類似度 $f_1$ | \AucFullText{} ± \AucFullTextSE{} | \AucCandText{} ± \AucCandTextSE{} |
| ドメイン一致度 $g_{\mathrm{Dom}}$ | \AucFullDomAgree{} ± \AucFullDomAgreeSE{} | \AucCandDomAgree{} ± \AucCandDomAgreeSE{} |
| ドメイン一致 $f_7$ | \AucFullDomMatch{} ± \AucFullDomMatchSE{} | \AucCandDomMatch{} ± \AucCandDomMatchSE{} |

: 表\ref{tab:auc}　1つの特徴量だけで，正解数式を不正解の数式からどれだけ分離できるか（AUC．Setting A のケースにおける平均 ± 標準誤差）．2つの列は，不正解の数式をどこから取るかが異なる．

### \ref{sec:whybase} TRACE がベースラインを上回る理由

2つの手法は，同じクエリと，数式の同じ項目を読む．また，ベースラインの2つの項の重みを学習し直しても，精度は向上しない（\ref{sec:mechanism}節）．違いは，変数重複の測り方にある．ベースラインの変数の項である I/O Jaccard は，共有する変数の数を，クエリ変数と数式の変数の和集合の大きさで割る．正解数式が含む変数は少ないが，クエリはモデル全体の変数を列挙する．入力変数が5個以下のケースでは，正解数式の変数は平均\VarsGtInLow{}個，クエリ変数は平均\QueryVarsInLow{}個であり，入力変数が21個以上のケースでは，\VarsGtInHigh{}個と\QueryVarsInHigh{}個である．そのため，正解数式の I/O Jaccard は，平均で\JacGtInLow{}から\JacGtInHigh{}に下がり，クエリとより多くの変数を共有する不正解の数式に追い越される．特異度は，共有する変数の数を数式の変数の数だけで割るので，このような数式では，クエリがどれだけ長くても1のままである．

この違いは，3つの観察を説明する．第一に，特異度だけで，Recall@20 の向上のほぼすべてが得られる（\ref{sec:mechanism}節）．第二に，2つの手法の差は，入力変数の数と正解数式の数とともに広がる（図\ref{fig:characteristic}）．第三に，正解集合が1式だけのケースでは，2つの手法の精度は等しい．このとき，クエリはその数式の変数だけを列挙するので，I/O Jaccard が1になるからである．集合考慮特徴は，数式を1式ずつスコア化する方法では得られない情報を加える．すなわち，候補を上位の数式と比べることで，上位20式の中で正解数式の順位を押し上げる（MAP で $\DiffMapStepThree$）．

この優位性は，ベンチマークの性質，すなわち，クエリが正解集合のすべての変数を列挙していることに基づく．モデルの中間変数を省いたクエリでは，中間変数を含む正解数式の特異度は1を下回る．したがって，ここで測った向上が，そのようなクエリでも得られるとは限らない．

## \ref{sec:errors} エラー分析と考察

TRACE が見落とした正解数式と，LLM のほうが精度の高かったケースを分析し，候補数と提示する数式の数の決め方を考察する．

### \ref{sec:whynot} TRACE の見落とし要因

候補はすべての正解数式を含んでいたので，見落としはすべて，第1段階ではなく第2段階で生じた．10分割の Setting A のテスト用ケースのうち，静的再ランキングがケースのすべての正解数式を上位20式に含めたのは\PctCompleteAProp{}%であり，ベースラインでは\PctCompleteABase{}%，Opus 5.5 では\PctCompleteAOpus{}%であった．静的再ランキングが正解数式を見落とすかどうかは，データベースの数式のうち，クエリ変数だけを含む数式，すなわち特異度が1の数式の数に依存した．このような数式の数は，1ケースあたり中央値で\NCovMedianA{}個であり，\NCases{}件のうち\NCovOverA{}件（\PctCovOverA{}%）では，リストの長さである20個を超える．20個以下のテスト用ケースでは，静的再ランキングは，どの分割でも正解数式を1つも見落とさなかった．20個を超えるテスト用ケースでは，その Recall@20 は\RecAOverProp{}であった．ベースラインの Recall@20 は，この2つのグループで\RecAWithinBase{}と\RecAOverBase{}，Opus 5.5 は\RecAWithinOpus{}と\RecAOverOpus{}であった．Setting B でも，静的再ランキングは，20個以下のケースで正解数式を1つも見落とさなかった．

原因は，第2段階が20式のリストを埋める方法にある．最も強い特徴量である特異度は，クエリ変数だけを含む数式を優先する．リストに入った2つの数式の特異度が異なるとき，特異度の高いほうが上位にある対は\PctPairsInOrderA{}%である．本ベンチマークでは，このような数式が，ほぼすべての正解数式を含む（\ref{sec:mechanism}節）．あるクエリに対して，このような数式がデータベースに20個を超えてあると，20個の枠にすべてを入れることはできない．このとき，ほかの特徴量がその中から選ぶことになるが，うまく選べない．この場合のリストは，このような数式を平均\NOneInListOverA{}個含み，残りは特異度のより低い数式である．数式の変数をクエリと比べる4個の特徴量は，同じ変数を持つ2つの数式に対して同じ値になる．たとえば，反応器の濃度の偏差と温度の偏差についての，線形化した収支式である．その結果，リストは，クエリ変数だけを含む不正解の数式を平均\CompCoveredAProp{}個含み，これらが，定義式や定常状態の式のようにクエリと共有する変数の少ない正解数式を押し出す．

1つの分割（乱数シード\FirstSeed{}）について，見落とした数式を救える特徴量があったかを調べた．この分割の\NErrCases{}件のテスト用ケースは\NErrGt{}個の正解数式を持ち，静的再ランキングは，そのうち\NMissed{}個を上位20式に入れられなかった（Recall@20 は\ErrRecall{}）．見落としのない\NSolved{}件は，平均で正解数式が\MeanKSolved{}個，入力変数が\MeanInSolved{}個であるのに対し，見落としのある\NUnsolved{}件は，\MeanKUnsolved{}個と\MeanInUnsolved{}個である．見落としのある各ケースで，見落とした数式のそれぞれを，上位20式に入った不正解の数式のそれぞれと対にし，見落とした数式のほうが特徴量の値が高い対の割合（同じ値の対は0.5と数える）を求めた．ケースで平均したこの割合は，潜在意味類似度で\RescueLatent{}，テキスト類似度で\RescueText{}，特異度で\RescueSpec{}，I/O Jaccard で\RescueJac{}であり，どれも0.5の付近かそれ以下である．

ここから，2つのことが分かる．第一に，20式という上限が，見落としの一因である．クエリごとに，クエリ変数だけを含む数式の数（ただし20以上）だけ数式を提示していれば，TRACE のランキングは，Setting A のテスト用ケースのすべての正解数式を含み，Setting B では，見落とした\NMissedTwentyB{}個のうち\NMissedExtendedB{}個を除くすべてを含んでいた．このようなリストの長さは，Setting A では中央値が\LenExtendedMedianA{}式，最大が\LenExtendedMaxA{}式である．第二に，20式の中で見落としをなくすには，現在の特徴量にない情報が必要である．たとえば，数式がどの変数を決めるかという情報があれば，同じ変数を持つ数式を区別できる．

### \ref{sec:strengths} TRACE が LLM を上回る理由

2つの手法は，20個の枠を異なる数式で埋める．Setting A のテスト用ケースでは，静的再ランキングのリストは，平均で，正解数式\CompCorrectAProp{}個，クエリ変数だけを含む不正解の数式\CompCoveredAProp{}個，クエリにない変数を含む数式\CompOutsideAProp{}個から成る．Opus 5.5 のリストでは，それぞれ\CompCorrectAOpus{}個，\CompCoveredAOpus{}個，\CompOutsideAOpus{}個であり，Haiku 5.5 のリストでは，クエリにない変数を含む数式が\CompOutsideAHaiku{}個である．

2つの LLM のうち精度の高い Opus 5.5 との差は，3つの違いで説明できる．1つ目は，リストの20個の枠の使い方である．Opus 5.5 は，枠の大半を，クエリにない変数を含む数式に使った．本ベンチマークでは，このような数式が正解数式になりうるケースは，\NWithIntermediate{}件しかない．LLM への指示には，\ref{sec:formulation}節の要件を記した．この要件は中間変数を許す．一方，ベンチマークのクエリが変数をほとんど省かないことは，指示に記していない．再ランキングのモデルは，この規則性を訓練用ケースから学習した．そのため，Opus 5.5 は，正解数式を最も見つけやすい場合，すなわち，正解数式が1つの場合（表\ref{tab:byk}）と，クエリ変数だけを含む数式が20個以下の場合（\ref{sec:whynot}節）でも，正解数式を見落とした．どちらの場合も，ベースラインのほうが Opus 5.5 より精度が高かった．2つ目は，数式1つあたりの情報量である．入力の上限のため，各数式について LLM に与えたのは，ID，ドメインラベル，表現だけであった．データベースは，100万トークンのうち\NDbTokens{}トークンを占めた．したがって，LLM は変数を数式の表現から読み取ったのに対し，TRACE は，記録された変数記号と文脈テキストを読む．3つ目は，再現性である．LLM のリストは，実行のたびに異なる（3回とも同じリストであったケースは\SameListOpus{}%）．また，指示どおり20個の ID を列挙した回答は，Opus 5.5 で\ShareOpusAsInstructed{}%，Haiku 5.5 で\ShareHaikuAsInstructed{}%であった．

### \ref{sec:llmbetter} LLM が優位なケース

ケースごとに，Opus 5.5 の3回の実行の Recall@20 の平均と，そのケースがテスト用ケースになる分割における静的再ランキングの Recall@20 の平均を比べた．Setting A の異なるテスト用ケース\NDistinctA{}件のうち，Opus 5.5 のほうが高いケースは\NOpusWinRec{}件（\ShareOpusWinRec{}%），等しいケースは\NOpusTieRec{}件，低いケースは\NOpusLossRec{}件であった．MAP@20 では，高いケースが\NOpusWinMap{}件，低いケースが\NOpusLossMap{}件であった．\NOpusWinRec{}件はすべて合成ケースであり，そのうち\NOpusWinSevenPlus{}件は，正解数式が7つ以上である．\NOpusWinRec{}件のうち\NOpusWinCopies{}件では，正解数式と表現が同じで ID が異なる数式が，両手法の上位20式に入っていた（1つのリストあたり，静的再ランキングで\CopiesPerListProp{}個，Opus 5.5 で\CopiesPerListOpus{}個）．ID による判定は，これらを不正解と数える．

Opus 5.5 のほうが高い\NOpusWinRec{}件の中で，Opus 5.5 が3回の実行のうち2回以上で上位20式に入れ，静的再ランキングが半数未満の分割でしか入れなかった正解数式は，\NOnlyOpusEq{}個であった．逆に，静的再ランキングが入れて Opus 5.5 が入れなかった正解数式は，\NOnlyPropEq{}個であった．この\NOnlyOpusEq{}個の数式を，両手法が入れた\NBothEq{}個の数式と比べると，クエリ変数との重複が小さく（I/O Jaccard の平均が\JacOnlyOpus{}，両手法が入れた数式では\JacBoth{}），説明文との類似度が低く（テキスト類似度が\TextOnlyOpus{}，同じく\TextBoth{}），変数が少なく（\VarsOnlyOpus{}個，同じく\VarsBoth{}個），第1段階の順位が低い（順位の中央値が\RankOnlyOpus{}位，同じく\RankBoth{}位）．例として，収支式の定常状態の形である，混合槽の $0 = w_1 x_1 + w_2 x_2 - w x$ や，エンタルピーの定義式 $\hat{H} = C (T - T_{\mathrm{ref}})$ がある．

Cross-source ケースでも，MAP@20 に同じ傾向が見られる．Cross-source ケースを，ケースの正解数式の I/O Jaccard の最小値によって3等分した．静的再ランキングの MAP@20 は，最小値の大きい2つのグループの\TerHighProp{}と\TerMidProp{}から，最小値の最も小さいグループの\TerLowProp{}に下がる．一方，Opus 5.5 の MAP@20 は，\TerOpusMin{}から\TerOpusMax{}の範囲にとどまる．Opus 5.5 の MAP@20 のほうが高いケースは，最小値の最も小さいグループで\TerLowWin{}%であり，ほかの2つのグループでは\TerMidWin{}%と\TerHighWin{}%である．Opus 5.5 の MAP@20 のほうが高い Cross-source ケースでは，Opus 5.5 の回答の\RankOneCrossOpus{}%で1位の数式が正解数式であったのに対し，静的再ランキングのリストでは\RankOneCrossProp{}%であった．

このように，LLM は，変数重複が弱い手がかりにしかならない場合に，より高い精度を示す．\NOpusWinRec{}件は，定義式や定常状態の式のように I/O Jaccard とテキスト類似度が低い正解数式を，LLM が意味的推論で拾ったケースである．正解数式が4つ以上のケースでは，Opus 5.5 は，訓練用ケースを使わずにベースラインも上回った．したがって，この比較は，ハイブリッド化の可能性を示している．TRACE の候補を LLM で再ランキングまたは補完すれば，LLM はデータベース全体ではなく短いプロンプトを1つ読むだけで済み，このような数式を拾える可能性がある．このハイブリッド手法の構築は，今後の課題である（\ref{sec:future}節）．

これらの違いは，2つの手法の使い分けを示唆する．TRACE は，正解が既知のケースがあれば，大規模なデータベース，複数のソースや多数の数式を用いるモデル，繰り返しのクエリに適している．同じクエリには同じランキングを返し，外部のサービスを呼び出さず，数分で学習できるからである．LLM は，そのようなケースのない分野に適しているが，費用がかかる．Opus 5.5 の1回の回答の費用は平均\CostPerCallOpus{}米ドルであり，その\ReadShareOpus{}%はデータベースを読む費用である．また，これより大きなデータベースは，そのままでは入力の上限に収まらない．この比較は，同じ開発元の2つのモデル，1ケースあたり3回の実行，データベースの1通りの与え方に限られる．数式1つあたりの情報を増やした場合や，クエリの作り方を指示に記した場合に LLM がどこまで到達するかは，示していない．

### \ref{sec:nonediscussion} 候補数と提示する数式の数

$N_1$ の規則（\ref{sec:hyper}節）は，すべての分割で $N_1 = \NOne$ を与え，このとき，候補はテスト用ケースのすべての正解数式も含んでいた．全\NCases{}件のケースでは，第1段階の順位付けは，すべての正解数式を上位\NOneAllGt{}式以内に置く（図\ref{fig:n1}）．$N_1$ を小さくすると，第1段階の順位が最も低い正解数式が失われ，大きくしても，不正解の候補が増えるだけである．候補の中では，I/O Jaccard だけで，正解数式を，無作為に選んだ不正解の数式より上位に置ける確率が\AucCandIoJac{}である（表\ref{tab:auc}）．したがって，無作為に選んだ不正解の候補の大半は，正解の候補と容易に区別できる．これは，すべての分割でハードネガティブサンプリングが採用されたことと整合する．この規則は，未知のケースですべての正解数式が候補に入ることを保証しない．また，規則が与える $N_1$ は，データベースが大きくなると増える可能性がある．

別のデータベースでは，候補数 $N_1$ と，提示する数式の数（$N_2$ と書く．本研究では20）を，改めて決める必要がある．そのデータベースに正解が既知のケースがあれば，$N_1$ は上の規則で決まる．なければ，大きめに設定すればよい．$N_1$ を大きくしても，増えるのは計算時間だけだからである．$N_2$ は，技術者が数式を読む労力と，モデルの数式を取りこぼすリスクのトレードオフで決まる．$N_2$ は，想定される最大のモデルの数式数（本ベンチマークでは\MaxKSynth{}）を上回るべきであり，クエリ変数だけを含む数式の数に応じて大きくすべきである．この数は，順位付けの前に，クエリごとに数えられる．その長さのリストであれば，Setting A のすべての正解数式を含んでいた（\ref{sec:whynot}節）．

![図\ref{fig:n1}　第1段階の候補数 $N_1$（対数目盛）と，(a) すべての正解数式が候補に入るケースの割合，(b) 候補被覆率（正解数式のうち候補に含まれるものの割合）．第1段階の重みは $(\WText, \WVar)$ である．点線は，付録の表\ref{tab:n1}で比べた $N_1$ の値を，実線は本研究の $N_1 = \NOne$ を示す．全ケースのすべての正解数式が候補に入るのは，$N_1 = \NOneAllGt$ のときである．](figures/fig_n1_coverage.png){width=100%}
