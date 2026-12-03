# -*- coding: utf-8 -*-
"""
Created on Fri Jul 19 12:34:02 2024

@author: dowel


Script created for the hackathon on 19th July 2024

Task identify interesting motifs:
    1. FB4Z/hDeltaA 
    2. Large FB neuron numbers - how similar to ring neuron
    3. 


"""

import Stable.ConnectomeFunctions as cf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering 
from scipy.cluster.hierarchy import dendrogram, leaves_list
import os
from neuprint import fetch_neurons, fetch_adjacencies, NeuronCriteria as NC

plt.rcParams['pdf.fonttype'] = 42 
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
#%% Tangential neuron analysis
from neuprint import fetch_neurons, NeuronCriteria as NC
from neuprint import queries 

#%% 

df,cf = fetch_adjacencies(NC(type='PFR_a'),NC(type='FB4P_b'))
#%%
pbdx = df['type']=='FB4P_b'

pdids =df['bodyId'][pbdx].to_numpy()
pfrids = df['bodyId'][~pbdx].to_numpy()
plotmat = np.zeros((len(pfrids),len(pdids)))
columns = np.empty(len(pfrids))
pfrinst = df['instance'][~pbdx].to_numpy()
for i,p in enumerate(pfrinst):
    columns[i] = int(p.split('C')[1][0])
   
csort = np.argsort(columns)
pfrids = pfrids[csort]
for i,ids in enumerate(pfrids):
    condx = cf['bodyId_pre']==ids
    t_p = cf['bodyId_post'][condx].to_numpy()
    tw= cf['weight'][condx].to_numpy()
    for it,tp in enumerate(t_p):
        pdx = pdids==tp
        plotmat[i,pdx] = tw[it]
    
plt.imshow(plotmat,vmin=0,vmax=20)
plt.yticks(np.arange(0,len(columns)),labels=pfrinst[csort])
plt.figure()
plt.plot(plotmat)
#%% Defined in out
out_dict  = cf.defined_in_out(['FB.*','hDelta.*','FC.*','PF.*','vDelta.*','FS.*'],['FB.*','hDelta.*','FC.*','PF.*','vDelta.*','FS.*'])

#%%
# Find neurons whose top inputs = top outputs
Names = out_dict['in_types']
conmat = out_dict['con_mat_sum']
for i,n in enumerate(Names):
    ins = conmat[:,i]
    ins = ins/np.sum(ins)
    outs = conmat[i,:]
    outs = outs/np.sum(outs)
    #indx = np.argmax(ins)
    #outdx = np.argmax(outs)
    
    touts = Names[outs>0.2]
    tins = Names[ins>0.2]
    shrd = [t for i,t in enumerate(tins) if t in touts]
    if np.shape(shrd)[0]>0:
        ndx = Names==shrd
        print(n,outs[ndx]*100,' ',shrd,ins[ndx]*100)
        
        #print(outs[ndx]*100,ins[ndx]*100)
    
#%%
plt.plot(outs)
plt.xticks(np.arange(0,len(outs)),labels=Names,rotation=90,fontsize=6)
plt.plot(ins)
#%% Full FSB connectivity matrix
out_dictF = cf.defined_in_out_full(['FB.*','hDelta.*','FC.*','PF.*','vDelta.*'],['FB.*','hDelta.*','FC.*','PF.*','vDelta.*'])
#%% 

out_dictF = cf.defined_in_out_full(['.*'],['.*'])

#%%
plt.close('all')
cm = out_dictF['conmat']
ndf = out_dictF['nDF']
types = ndf['type'].to_numpy()
t_types = ['FB4R','FB4X','FB5AB','FB4P_b','FB5I','FB4Z','FB4M','FB4L',
           'hDeltaA','hDeltaB','hDeltaC','hDeltaD','hDeltaE','hDeltaF','hDeltaG',
           'hDeltaH','hDeltaI','hDeltaJ','hDeltaK']
t_types = ['hDeltaA','hDeltaB','hDeltaC','hDeltaD','hDeltaE','hDeltaF','hDeltaG',
           'hDeltaH','hDeltaI','hDeltaJ','hDeltaK']
plt.figure()

for i,t in enumerate(t_types):

    tdx = types==t
    #plt.imshow(cm[:,tdx],vmin=-10,vmax=10,cmap='coolwarm')
    x = cm[:,tdx]
    y = cm[tdx,:].transpose()
    x = x/np.sum(x,axis=0)
    y = y/np.sum(y,axis=0)
    gz = np.logical_or(x>0.01,y>0.01)
    gz2 = np.sum(gz,axis=1)>0
    x = x[gz2,:]
    y = y[gz2,:]
    plt.subplot(3,4,i+1)
    #plt.figure()
    t_types = types[gz2]
    utypes = np.unique(t_types)
    cmap = plt.cm.hsv(np.linspace(0, 1, len(utypes)))
    cvec = np.zeros_like(x)
    for i,ut in enumerate(utypes):
        ut_dx = t_types==ut
        cvec[ut_dx,:] = i
        
        
    plt.scatter(x[:],y[:],c =cvec)
    for i,ut in enumerate(utypes):
        if 'FB' in ut:
            ut_dx = t_types==ut
            xmn = np.mean(x[ut_dx])
            ymn = np.mean(y[ut_dx])
            plt.text(xmn,ymn,ut,color=[0.8,0.3,0.3],fontsize=20)
    plt.title(t)
    mx = np.max(x)
    my = np.max(y)
    mxy = max(mx,my)
    plt.xlim([0,mxy])
    plt.ylim([0,mxy])
    plt.xlabel('Post-neuron')
    plt.ylabel('Pre-neuron')
#plt.plot(cm[:,tdx],color='k')
#plt.plot(-cm[tdx,:].transpose(),color='r')
#%%
def save_top_in_out(neuron,savedir,threshold=10):
    ndf,ndf2 = fetch_neurons(NC(type=neuron))
    typelib_u, t_inputs, ncells = cf.top_inputs(neuron)
    typelib_ou, t_outputs, ncells_o =cf.top_outputs(neuron)
    
    
    plt.figure(figsize=(4,10))
    ndx = typelib_ou!='None'
    out_mean = t_outputs[ndx]/len(ndf)
    pltdx = out_mean>threshold
    ploty = np.zeros((2,sum(pltdx)))
    py = out_mean[pltdx]
    I = np.argsort(py)
    ploty[0,:] = py[I]
    plotlabs = typelib_ou[ndx]
    plotlabs = plotlabs[pltdx]
    x = np.zeros((2,sum(pltdx)))
    x[0,:] = np.arange(0,sum(pltdx))
    x[1,:] = np.arange(0,sum(pltdx))
    plt.plot(ploty,x,linewidth=8,color=[0.8,0.8,0.8])
    plt.yticks(x[0,:],labels=plotlabs[I])
    plt.xlabel('Mean synapse count')
    plt.subplots_adjust(left=0.3)
    plt.ylim([np.min(x[:])-0.5,np.max(x[:])+0.5])
    plt.title('Top ' + neuron + ' outputs')
    savename = os.path.join(savedir,'Top' +neuron+'Outputs.pdf')
    plt.savefig(savename)
    savename = os.path.join(savedir,'Top' +neuron+'Outputs.png')
    plt.savefig(savename)
    
    plt.figure(figsize=(4,10))
    ndx = typelib_u!='None'
    out_mean = t_inputs[ndx]/len(ndf)
    pltdx = out_mean>threshold
    ploty = np.zeros((2,sum(pltdx)))
    py = out_mean[pltdx]
    I = np.argsort(py)
    ploty[0,:] = py[I]
    plotlabs = typelib_u[ndx]
    plotlabs = plotlabs[pltdx]
    x = np.zeros((2,sum(pltdx)))
    x[0,:] = np.arange(0,sum(pltdx))
    x[1,:] = np.arange(0,sum(pltdx))
    plt.plot(ploty,x,linewidth=8,color=[0.8,0.8,0.8])
    plt.yticks(x[0,:],labels=plotlabs[I])
    plt.xlabel('Mean synapse count')
    plt.subplots_adjust(left=0.3)
    plt.ylim([np.min(x[:])-0.5,np.max(x[:])+0.5])
    plt.title('Top ' + neuron + ' inputs')
    savename = os.path.join(savedir,'Top' +neuron+'Inputs.pdf')
    plt.savefig(savename)
    savename = os.path.join(savedir,'Top' +neuron+'Inputs.png')
    plt.savefig(savename)
    
    
#%%
plt.close('all')
savedir = r"Y:\Data\Connectome\Connectome Mining\TopInOut"
neurons =[
    # 'FS1A','FS1B','FS2','FS3',
    'FS4A','FS4B','FS4C'
    # 'vDeltaA_a','vDeltaA_b','vDeltaB','vDeltaC','vDeltaD','vDeltaE','vDeltaF','vDeltaG',
    # 'vDeltaH','vDeltaI','vDeltaJ','vDeltaK','vDeltaM'
    #'FB5Q'
    #'PFL3','FB5A','FB5G'
    #'FB6Q',#'FB6T','FB5B','FB5L','FB6N'
    # 'hDeltaA','hDeltaB','hDeltaD','hDeltaE','hDeltaG','hDeltaI','hDeltaH','hDeltaL','hDeltaM',
    # 'FB5AB','FB6E','FB6C_b','FB6D','FB6P'
    # 'FB6A','FB7B','FC2B','FC2A','FC2C','FB4R','PFGs','PFR_a','FB4X','FB4P_b',
    #       'FB5I','FB4M','FB5A','FB6H','hDeltaC','hDeltaF','hDeltaB','hDeltaJ','hDeltaK'
    ]
for n in neurons:
    save_top_in_out(n,savedir)
    
 


#%%
def save_top_in_out_sorted(neuron,savedir,threshold=10,rois=None):
    type_order = ['PFL','FS','hDelta','vDelta','FC','PFN','FB']
    ndf,ndf2 = fetch_neurons(NC(type=neuron))
    typelib_u, t_inputs, ncells = cf.top_inputs(neuron,rois=rois)
    typelib_ou, t_outputs, ncells_o =cf.top_outputs(neuron,rois=rois)
    
    
    plt.figure(figsize=(4,10))
    ndx = typelib_ou!='None'
    out_mean = t_outputs[ndx]/len(ndf)
    pltdx = out_mean>threshold
    ploty = np.zeros((2,sum(pltdx)))
    py = out_mean[pltdx]
    I = np.argsort(-py)
    psort = py[I]
    plotlabs = typelib_ou[ndx]
    plotlabs = plotlabs[pltdx]
    plotlabs = plotlabs[I]
    ordered_index = np.array([],dtype='int')
    idx_array = np.arange(0,len(plotlabs))
    for t in type_order:
        
        match =np.where( np.char.startswith(plotlabs, t))[0]
        ordered_index = np.append(ordered_index,match)
        
    ordered_index = np.append(ordered_index,idx_array[~np.in1d(idx_array,ordered_index)])
    
    ploty[0,:] = psort[ordered_index]
    
    x = np.zeros((2,sum(pltdx)))
    x[0,:] = -np.arange(0,sum(pltdx))
    x[1,:] = -np.arange(0,sum(pltdx))
    
    
    
    #plt.plot(ploty,x,linewidth=8,color=[0.8,0.8,0.8])
    plt.barh(x[0,:],width=ploty[0,:],color=[0.8,0.8,0.8],height=0.5)
    plt.yticks(x[0,:],labels=plotlabs[ordered_index])
    plt.xlabel('Mean synapse count')
    plt.subplots_adjust(left=0.3)
    plt.ylim([np.min(x[:])-0.5,np.max(x[:])+0.5])
    plt.title('Top ' + neuron + ' outputs')
    savename = os.path.join(savedir,'Top' +neuron+'Outputs.pdf')
    plt.savefig(savename)
    savename = os.path.join(savedir,'Top' +neuron+'Outputs.png')
    plt.savefig(savename)
    
    plt.figure(figsize=(4,10))
    ndx = typelib_u!='None'
    out_mean = t_inputs[ndx]/len(ndf)
    pltdx = out_mean>threshold
    ploty = np.zeros((2,sum(pltdx)))
    py = out_mean[pltdx]
    I = np.argsort(-py)
    psort = py[I]
    plotlabs = typelib_u[ndx]
    plotlabs = plotlabs[pltdx]
    plotlabs = plotlabs[I]
    ordered_index = np.array([],dtype='int')
    idx_array = np.arange(0,len(plotlabs))
    for t in type_order:
        
        match =np.where( np.char.startswith(plotlabs, t))[0]
        ordered_index = np.append(ordered_index,match)
        
    ordered_index = np.append(ordered_index,idx_array[~np.in1d(idx_array,ordered_index)])
    
    ploty[0,:] = psort[ordered_index]
    
    x = np.zeros((2,sum(pltdx)))
    x[0,:] = -np.arange(0,sum(pltdx))
    x[1,:] = -np.arange(0,sum(pltdx))
    plt.barh(x[0,:],width=ploty[0,:],color=[0.8,0.8,0.8],height=0.5)
    #plt.plot(ploty,x,linewidth=8,color=[0.8,0.8,0.8])
    plt.yticks(x[0,:],labels=plotlabs[ordered_index])
    plt.xlabel('Mean synapse count')
    plt.subplots_adjust(left=0.3)
    plt.ylim([np.min(x[:])-0.5,np.max(x[:])+0.5])
    
    # ploty[0,:] = py[I]
    # plotlabs = typelib_u[ndx]
    # plotlabs = plotlabs[pltdx]
    # x = np.zeros((2,sum(pltdx)))
    # x[0,:] = np.arange(0,sum(pltdx))
    # x[1,:] = np.arange(0,sum(pltdx))
    # plt.plot(ploty,x,linewidth=8,color=[0.8,0.8,0.8])
    # plt.yticks(x[0,:],labels=plotlabs[I])
    # plt.xlabel('Mean synapse count')
    # plt.subplots_adjust(left=0.3)
    # plt.ylim([np.min(x[:])-0.5,np.max(x[:])+0.5])
    # plt.title('Top ' + neuron + ' inputs')
    plt.xlim([0,250])
    savename = os.path.join(savedir,'Top' +neuron+'Inputs.pdf')
    plt.savefig(savename)
    savename = os.path.join(savedir,'Top' +neuron+'Inputs.png')
    #plt.savefig(savename)
#%% Plot top in  lines
plt.close('all')
columnars = ['hDelta','vDelta','PFN','FC3','FS','PFR']
neurons = ['FC2A','FC2B','FC2C']
cols = np.array([],dtype=str)
scale=50
sphere_scale=2000 # marker area (pt^2) per unit input proportion
for i,neuron in enumerate(neurons):

    rois = None
    tmin = 10
    ndf,ndf2 = fetch_neurons(NC(type=neuron))
    typelib_u, t_inputs, ncells = cf.top_inputs(neuron,rois=rois)
    t_inputs = t_inputs/len(ndf) # average syn count per cell
    t_input_prop = t_inputs/np.sum(t_inputs)
    tdx = t_inputs>=tmin
    typelib_u=typelib_u[tdx]
    t_inputs = t_inputs[tdx]
    t_input_prop = t_input_prop[tdx]
    ordered_index = np.array([],'int')
    
    for c in columnars:
        match = np.where(np.char.startswith(typelib_u,c))[0]
        ordered_index = np.append(ordered_index,match)

    coltypes = typelib_u[ordered_index]
    input_propplot = t_input_prop[ordered_index]
    
    if i==0:
        cols = np.append(cols,coltypes)
    else:
        cdx = np.in1d(coltypes,cols)
        cols = np.append(cols,coltypes[~cdx])
    colnum = np.arange(0,len(cols))
    
oi2 = np.array([],'int')
for c in columnars:
    match = np.where(np.char.startswith(cols,c))[0]
    oi2 = np.append(oi2,match)
cols = cols[oi2]

for i,neuron in enumerate(neurons):
    rois = None
    tmin = 10
    ndf,ndf2 = fetch_neurons(NC(type=neuron))
    typelib_u, t_inputs, ncells = cf.top_inputs(neuron,rois=rois)
    t_inputs = t_inputs/len(ndf) # average syn count per cell
    t_input_prop = t_inputs/np.sum(t_inputs)
    tdx = t_inputs>=tmin
    typelib_u=typelib_u[tdx]
    t_inputs = t_inputs[tdx]
    t_input_prop = t_input_prop[tdx]
    ordered_index = np.array([],'int')
    for c in columnars:
        match = np.where(np.char.startswith(typelib_u,c))[0]
        ordered_index = np.append(ordered_index,match)

    coltypes = typelib_u[ordered_index]
    input_propplot = t_input_prop[ordered_index]
    
    # if i==0:
    #     cols = np.append(cols,coltypes)
    # else:
    #     cdx = np.in1d(coltypes,cols)
    #     cols = np.append(cols,coltypes[~cdx])
    # colnum = np.arange(0,len(cols))
    # print(cols)
    for ic,c in enumerate(coltypes):
        x = [colnum[cols==c][0],i*2+6]
        y = [10,0]
        lw = input_propplot[ic]*scale
        plt.figure(1)
        plt.plot(x,y,color='k',linewidth=lw)
        plt.figure(2)
        plt.scatter(colnum[cols==c][0],-i,s=input_propplot[ic]*sphere_scale,
                    color='k',edgecolor='none')
    plt.figure(1)
    plt.text(i*2+6,-2,neuron,horizontalalignment='center',fontsize=6)
    plt.figure(2)
    plt.text(-1,-i,neuron,horizontalalignment='right',verticalalignment='center',fontsize=6)
plt.figure(1)
for ic,c in enumerate(cols):
    plt.text(ic,11,c,horizontalalignment='center',fontsize=6)
plt.ylim([-5,12])
plt.savefig(os.path.join(r'Y:\Presentations\2026\03_CSHL\Panels','FC2_inputs.pdf'))
plt.figure(2)
for ic,c in enumerate(cols):
    plt.text(ic,0.7,c,horizontalalignment='center',verticalalignment='bottom',
             rotation=90,fontsize=6)
plt.xlim([-4,len(cols)])
plt.ylim([-len(neurons)+0.5,2.5])
plt.gca().set_aspect('equal')
plt.axis('off')
legend_props = [0.02,0.05,0.1]
handles = [plt.Line2D([],[],marker='o',linestyle='none',color='k',
                      markersize=np.sqrt(p*sphere_scale),label=f'{p*100:.0f}%')
           for p in legend_props]
plt.legend(handles=handles,title='Fraction of input',loc='upper center',
           bbox_to_anchor=(0.5,0.02),ncol=len(legend_props),frameon=False,
           fontsize=6,title_fontsize=6,labelspacing=1.5,columnspacing=2.5)
plt.savefig(os.path.join(r'Y:\Presentations\2026\03_CSHL\Panels','FC2_inputs_spheres.pdf'),
            bbox_inches='tight')
#%% Compiled bar graph of all neurons
plt.close('all')
columnars = ['hDelta','vDelta','PFN','FC','PFR']
tangentials = ['FB']
neurons = ['FC2A','FC2B','FC2C']

supertypes = columnars+tangentials
scmap = plt.cm.tab10(np.linspace(0,1,len(supertypes)))

scmap = np.array([[0,139,198],
               [132,135,180],
              [ 0,176,166],
              [93,171,211],
              [196,121,81],
              [138,200,131]])/255
supercolors = dict(zip(supertypes,scmap))
label_thresh = 50 # tune this if labels get too crowded
fsize = 6
plt.figure()
bar_h = 0.7
group_gap = 2
ytick_pos = np.array([])
for i,neuron in enumerate(neurons):
    rois = None
    tmin = 10
    ndf,ndf2 = fetch_neurons(NC(type=neuron))
    typelib_u, t_inputs, ncells = cf.top_inputs(neuron,rois=rois)
    t_inputs = t_inputs/len(ndf) # average syn count per cell
    tdx = t_inputs>=tmin
    typelib_u = typelib_u[tdx]
    t_inputs = t_inputs[tdx]

    y_col = i*group_gap
    y_tan = y_col-1
    ytick_pos = np.append(ytick_pos,y_col)

    left = 0
    for st in columnars:
        match = np.where(np.char.startswith(typelib_u,st))[0]
        match = match[np.argsort(-t_inputs[match])]
        for m in match:
            width = t_inputs[m]
            plt.barh(y_col,width,left=left,color=supercolors[st],height=bar_h,edgecolor='w',linewidth=1)
            if width>label_thresh:
                plt.text(left+width/2,y_col,typelib_u[m],ha='center',va='center',fontsize=fsize)
            left = left+width

    left = 0
    for st in tangentials:
        match = np.where(np.char.startswith(typelib_u,st))[0]
        match = match[np.argsort(-t_inputs[match])]
        for m in match:
            width = t_inputs[m]
            plt.barh(y_tan,width,left=left,color=supercolors[st],height=bar_h,edgecolor='w',linewidth=1)
            if width>label_thresh:
                plt.text(left+width/2,y_tan,typelib_u[m],ha='center',va='center',fontsize=fsize)
            left = left+width

plt.yticks(ytick_pos,labels=neurons)
plt.xlabel('Mean input synapse count')
handles = [plt.Rectangle((0,0),1,1,color=supercolors[st]) for st in supertypes]
plt.legend(handles,supertypes,bbox_to_anchor=(1.05,1),loc='upper left')
plt.subplots_adjust(right=0.75)
savedir = r'Y:\Applications\K99\PHS 398 Career Development Award Supplemental Form\Figures\Figure3'
plt.savefig(os.path.join(savedir,'FC2_inputs_ranked.pdf'))

#%%







out_mean = t_inputs[ndx]/len(ndf)
pltdx = out_mean>threshold
ploty = np.zeros((2,sum(pltdx)))
py = out_mean[pltdx]
I = np.argsort(-py)
psort = py[I]
plotlabs = typelib_u[ndx]
plotlabs = plotlabs[pltdx]
plotlabs = plotlabs[I]
ordered_index = np.array([],dtype='int')
idx_array = np.arange(0,len(plotlabs))
for t in type_order:
    
    match =np.where( np.char.startswith(plotlabs, t))[0]
    ordered_index = np.append(ordered_index,match)
    
ordered_index = np.append(ordered_index,idx_array[~np.in1d(idx_array,ordered_index)])

ploty[0,:] = psort[ordered_index]

x = np.zeros((2,sum(pltdx)))
x[0,:] = -np.arange(0,sum(pltdx))
x[1,:] = -np.arange(0,sum(pltdx))
plt.barh(x[0,:],width=ploty[0,:],color=[0.8,0.8,0.8],height=0.5)
#plt.plot(ploty,x,linewidth=8,color=[0.8,0.8,0.8])
plt.yticks(x[0,:],labels=plotlabs[ordered_index])
plt.xlabel('Mean synapse count')
plt.subplots_adjust(left=0.3)
plt.ylim([np.min(x[:])-0.5,np.max(x[:])+0.5])



#%%
plt.close('all')
savedir = r"Y:\Papers, Review, Theses\RutaLabPapers\ET_2024\MyContribution\SupplementalPanels"
neurons =[
    'PFNp_a','PFNp_b','PFNp_c','PFNp_d','PFNp_e'
    #'OA-VPM3'
    #'FC2A','FC2B','FC2C'
    #'PFL3','FB5A','FB5G'
    #'FB6Q',#'FB6T','FB5B','FB5L','FB6N'
    # 'hDeltaA','hDeltaB','hDeltaD','hDeltaE','hDeltaG','hDeltaI','hDeltaH','hDeltaL','hDeltaM',
    # 'FB5AB','FB6E','FB6C_b','FB6D','FB6P'
    # 'FB6A','FB7B','FC2B','FC2A','FC2C','FB4R','PFGs','PFR_a','FB4X','FB4P_b',
    #       'FB5I','FB4M','FB5A','FB6H','hDeltaC','hDeltaF','hDeltaB','hDeltaJ','hDeltaK'
    ]
for n in neurons:
    save_top_in_out_sorted(n,savedir)
    