# 进度速览
tr '\r' '\n' < _ppo_combo.log | grep -E "^✅ Iter" | tail -5
echo "--- 已完成轮数 / 100 ---"
tr '\r' '\n' < _ppo_combo.log | grep -c "^✅ Iter"
echo "--- 评估结果 ---"
tr '\r' '\n' < _ppo_combo.log | grep -E "Eval Result|True Best"
