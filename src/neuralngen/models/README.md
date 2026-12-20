# LSTM

NgenLSTM.from_config derives input dimensions from ordered feature lists. Inputs use batch-first layout. The optional state tuple uses PyTorch layout [1, batch, hidden]. Returned h_n and c_n use [batch, 1, hidden].
