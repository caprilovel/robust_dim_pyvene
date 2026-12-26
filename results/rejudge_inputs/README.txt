重新打分用的输入文件（2026-12-26 整理）

内容
  6 个 baseline 方法（plain_noisy、oracle_clean、cosine、tau2、median_of_means、anchored_shrinkage）
  在 18 个设置下的生成结果，共 108 个文件；每个设置另带一个 meta.json，打分脚本靠它选择评分说明。
  文件取自仓库 origin/master（提交 d4f7c7c），目录结构和 results/ 下完全一样：
    multi_model_steering/<模型>/<数据集>/<方法>.json              gibberish 30% 污染
    multi_model_steering_crossdomain/<模型>/<数据集>/<方法>.json   跨域 40% 污染
  已核对：每个文件里的输出和现有 *_judged.json 里被打分的输出完全相同。

为什么要重打
  这 108 个文件现有的 *_judged.json 是旧版打分脚本打的，文件里没有记录打分模型；
  soft vote、soft vote (auto)、GER-steer、angular steering 是 gpt-5.4-2 打的。
  同样的未 steer 输出，两组给出的分数不同，所以图里跨组的线不能直接比较。

怎么打
  用当前版本的 judge_steering.py（只调用 gpt-5.4-2），对每个方法文件运行：
      python judge_steering.py --input <文件路径>
  它会在同一目录写出 <方法>_judged.json。一次跑完全部文件：
      find rejudge_inputs -name "*.json" ! -name "meta.json" ! -name "*_judged.json" | sort | \
          while read f; do python judge_steering.py --input "$f"; done
  一共 47,700 次打分调用（108 个文件，每个 50 个 prompt，6 到 12 个强度）。

打完之后
  把新生成的 *_judged.json 按相同的相对路径放回 results/multi_model_steering/ 和
  results/multi_model_steering_crossdomain/，覆盖旧的 *_judged.json，然后重新画图。
