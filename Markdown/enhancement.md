# Way to enhancement

From simulation we obtain raw histograms and parameters using `createAllSystemsHistogram` from `numericalConsistency.py`. This data is then processed to create final histograms and maneuver matrices suitable for analysis and visualization.
Crucial histograms are: 

 $\tilde H$ as raw histogram data, then its binning $\Delta v$, box velocity $U$, bin centers in velocity $v_{\text{in}}$, total particles $N$, box size $L$, total simulation time $T$, and active size $A$.

In practice the $T$ has to be equal or smaller than some numnber obtained from analytic flux, otherwise the particles will acumulate in the box. For equality the particles will not experience any acceleration.

The outcomming manoeuvre matrix is computed as:

$$ M(v_{\mathrm{out}} |v_{\mathrm{in}}) = \frac{H^\#(v_{\mathrm{out}},v_\mathrm{in})}{N^\#\Delta v}\; , \mathrm{for}\ v_{\mathrm{out}} \leq v_{\mathrm{esc}} $$

and in some sense it is conditional probability density of outgoing velocity given incoming velocity. Note that it is not normalised over $v_{\mathrm{out}}$. The missing probability is the one of escape.

The next step is to include the 

$$W(v_{\mathrm{out}}, v_{\mathrm{in}} ) = p(v_{\mathrm{in}}) M(v_{\mathrm{out}} |v_{\mathrm{in}}) \iint \mathrm{d}(V, t) \left[{A J_{\mathrm{box}}(v_{\mathrm{in}}) \frac{\rho(r)}{M^\circledast}}\right] n_*(r) N_*(t)  $$