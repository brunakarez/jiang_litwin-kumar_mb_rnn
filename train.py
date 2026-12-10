import torch
import time
from datetime import datetime
from pathlib import Path
from torch.autograd import Variable
import numpy as np
import matplotlib.pyplot as plt

import training_config as config

# Training options. These scripts share variables through exec(), so the
# settings here control model definition, trial generation, and simulation.
doplot = True #show output during training
norecur = False #no recurrent MBON output circuitry
firstorder_only = False #only train for first-order trials
dostdp = True #do dopamine-dependent STDP updates

# Each epoch presents a fresh batch of trials to the model
B = config.training_batch_size #batch size

training = config.get_training_settings(firstorder_only)
Nepochs = training["n_epochs"]
probs = training["probs"]

alphada = config.alpha_da #regularization parameter for dopamine activity
lr = config.learning_rate * np.ones(Nepochs) #learning rate
Nepochspc = max(int(Nepochs/100),1) #plot training status after this interval

# Load model parameters and plotting helpers into this script's namespace.
exec(open("definemodel.py").read())
exec(open("plotutils.py").read())
if norecur:
    # Disable selected recurrent pathways and optimize only the remaining
    # trainable parameters (the feedback-to-DAN pathway, biases, inputs, readout).
    Jmm.data[:] = 0
    Jmo.data[:] = 0
    Jdm.data[:] = 0
    Jdd.data[:] = 0
    Jom.data[:] = 0
    Jod.data[:] = 0
    Joo.data[:] = 0
    train_vars = [Jdo,bm,bd,bo,wou,wrm]

exec(open("gentrials.py").read())

# RMSprop updates the network parameters after each batch. KC-to-MBON weights
# are updated online inside runmodel.py, not by this optimizer.
opt = torch.optim.RMSprop(train_vars,lr=lr[0])

# Store one scalar training loss per epoch.
track_loss = np.zeros(Nepochs)

# Store, for every epoch, |W^{KC->MBON}(t+1) - W^{KC->MBON}(t)| for all t of each trial in the batch
store_dw_summary = config.track_dw_summary and dostdp
if store_dw_summary:
    dw_summary = np.zeros([Nepochs,T,B],dtype=np.float32)

lastt = time.time()
for ei in range(Nepochs):
    # Apply this epoch's learning rate (currently constant across epochs).
    for g in opt.param_groups:
        g['lr'] = lr[ei]

    # Generate B new trial sequences and their desired readout trajectories.
    s0,u0,rtarg0,tinfo = genrandtrials(B,probs)

    # Reset neural activity, plastic KC-to-MBON weights, and eligibility traces
    # at the beginning of each trial in the batch.
    m0,d0,o0,w0,sbar0,dastdpbar0 = geninitialcond(B)

    # Simulate the trial through time, producing activity, readout, and loss
    # components used below. runmodel.py reads the arrays and parameters above.
    exec(open("runmodel.py").read())

    # Match the model readout to the target valence and penalize excess
    # dopamine activity during baseline periods.
    loss_err = torch.sum(torch.pow(r-rtarg,2))/B
    loss_da = alphada*dacost/B
    loss = loss_err + loss_da
    track_loss[ei] = loss
    if store_dw_summary:
        dw_summary[ei] = np.abs(dwa).sum(axis=(1,2))

    # Backpropagate through the simulated batch and update train_vars.
    loss.backward()
    opt.step()
    opt.zero_grad()

    # Periodically show the loss history plus one example trial (batch item 0).
    if (ei % Nepochspc) == 0:
        if doplot:
            plt.clf()
            # Two extra panels for the KC-to-MBON weight changes when they exist.
            npanels = 6 if dostdp else 4
            fig = plt.figure(figsize=(6,2*npanels))
            plt.subplot(npanels,1,1)
            if ei > 0:
                plt.semilogy(track_loss[:ei])
            plt.xlim(0,Nepochs)
            plt.xlabel("epoch")
            plt.ylabel("loss")

            plt.subplot(npanels,1,2)
            plottarg(r.detach().numpy()[:,:,0],rtarg.detach().numpy()[:,:,0],tinfo[0])
            plt.ylabel("valence")

            plt.subplot(npanels,1,3)
            plotunits(da[:,:,0],tinfo[0])
            plt.ylabel("DAN activity")
            plt.xlabel("Time (s)")

            plt.subplot(npanels,1,4)
            plotunits(ma[:,:,0],tinfo[0])
            plt.ylabel("MBON activity")
            plt.xlabel("Time (s)")

            if dostdp:
                # Total |W(t+1) - W(t)| over all KC-to-MBON synapses, per step
                # and cumulated over the trial.
                ax_abs = plt.subplot(npanels,1,5)
                ax_cum = plt.subplot(npanels,1,6)
                plotweightchanges(dwa[:,:,:,0],tinfo[0],ax_abs,ax_cum)

            plt.tight_layout()

            plt.pause(.0001)
            plt.show()

        curt = time.time()
        print("\r" + str(int(ei/Nepochspc)) + "%, ", np.round(curt-lastt,2), "seconds", end="")
        lastt = curt


if store_dw_summary:
    train_dir = Path("results") / ("train_" + datetime.now().strftime(config.run_stamp_format))
    train_dir.mkdir(parents=True, exist_ok=True)
    dw_summary_path = train_dir / "dw_summary.npy"
    np.save(dw_summary_path, dw_summary)
    print("\nSaved weight-change summary", dw_summary.shape, "to", dw_summary_path)
