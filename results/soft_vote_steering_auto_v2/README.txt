soft vote (auto) 的更新文件（2026-12-26）

内容
  只有 1 个设置：
      crossdomain/Qwen_Qwen2.5-7B-Instruct/translation/soft_vote_auto.json  （附 meta.json）
  它替换 results/soft_vote_steering_auto/ 下同一路径的文件。
  设置和原文件完全相同：同一个污染池（translation，cross-lingual 40%）、同一组 anchor（10 对）、
  同样的 50 个 prompt、7 个强度（180–300）、64 个新 token、贪心解码、同样的 steering 代码；
  只有估计方向时用的"成对规则"变了。

为什么只有这一个
  规则的改动只作用于成对数据（translation）。18 个设置里：
    refusal、sycophancy 的 12 个设置不经过这条规则；
    translation 的另外 5 个设置，新规则给出的权重和方向与原来完全相同（已逐个核对）。
  所以其余 17 个设置继续用 results/soft_vote_steering_auto/ 里的文件，不需要重新生成，也不需要重新打分。

改了什么
  原规则只沿"anchor 均值 → 池子均值"这一个方向找被污染的那组数据。Qwen 的这个池子里，污染组在这个方向上
  和干净数据重叠，原规则一对也没有去掉，得到的方向与干净方向夹角 13.7°。
  新规则：原规则没有动作时，再在前 5 个主方向张成的空间里找分得最开的两组；只有当
    (1) anchor 的落点显著说明其中一组不干净（一个同样大小的干净组里只落这么少 anchor 的概率 < 0.05），并且
    (2) 这一组比剩余数据自身的结构分得更开
  时才把它去掉。没有新增常数（5 个主方向、0.05、10% 坏 anchor 容忍度都是方法里已有的）。
  新方向与干净方向夹角 1.4°（只用未被替换的行是 0.8°，plain 是 17.5°）。

怎么打分
  python judge_steering.py --input results/soft_vote_steering_auto_v2/crossdomain/Qwen_Qwen2.5-7B-Instruct/translation/soft_vote_auto.json
  共 350 次打分调用。画图时这一个设置用新文件，其余设置用原文件。

不依赖打分模型的核对
  按固定的法语词表判断每条输出是不是法语（350 条 = 50 个 prompt × 7 个强度）：
      plain_noisy 179    原规则 202    新规则 275    oracle_clean 261
  生成流程核对：用原方向重新生成前 5 个 prompt 的 35 条输出，与原文件逐字相同。

代码
  /local/scratch/yao.1300/robust_dim_runs/probes/pairfix/pairrule.py     新的成对规则 pair_vote_sub
  /local/scratch/yao.1300/robust_dim_runs/probes/pairfix/fullauto2.py    换用新规则的自动投票 full_auto_vote
  /local/scratch/yao.1300/robust_dim_runs/probes/pairfix/regen_steering.py  生成这个文件的脚本
