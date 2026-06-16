import os
os.environ["DDEBACKEND"] = "pytorch"  
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import torch
import deepxde as dde
from src.model.laaf import DNN_LAAF
import os


bbox = [-10, 10, -10, 10, 0, 5]   # x1min, x1max, x2min, x2max, tmin, tmax (unit: cm, min)
geom = [[-10, 10], [-10, 10]]
height = 0.2
radius = 5
input_dim = 3
output_dim = 3
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

def load_model(pt_file='50000.pt', device='cpu', layers=5, method="laaf"):  
    net = DNN_LAAF(layers-1, 300, input_dim, output_dim)  
    # net = DNN_LAAF(layers-1, hidden_size, input_dim, output_dim)  
    
    net = net.float()    
    state_dict = torch.load(pt_file, map_location=device, weights_only=True)
    net.load_state_dict(state_dict.get('model_state_dict'))
    net.eval()
    return net.to(device)   


def test_mesh_points_and_results(net, timesplit):
    # Test mesh points
    xx, yy, tt = np.meshgrid(np.linspace(bbox[0], bbox[1], 100),
                            np.linspace(bbox[2], bbox[3], 100),
                            np.linspace(bbox[4], bbox[5], timesplit))
    
    points = np.vstack((xx.flatten(), yy.flatten(), tt.flatten())).T
    with torch.no_grad():
        u_pred = net(torch.tensor(points).float().to(device))
    u_pred = u_pred.detach().cpu().numpy().reshape((*xx.shape, -1))
    return xx, yy, tt, points, u_pred  #numpy

def rain_intensity(t):
    _temp = np.abs(t - 2.5) / 0.5
    ## the accumulative rainfall depth (m) is  0.024019249187982226 m
    value = 73.77884395200002 * (_temp * 0.13 + 18.1) / np.pow(_temp + 18.1, 1.870) / 10. #cm/min
    return value

def cum_rain_func(times):
    from scipy.integrate import quad
    cum_rain = [quad(rain_intensity, 0, _t)[0] for _t in times]
    return cum_rain

# plot graph comparison between PINN and true value
def plot_1_4_cases_rain(save_path, net1, net2, net3, net4):
    """for the cases of: flat_rain,cosine_bump_rian,cosine_depression_rain,tidal_rain"""
    water_level = 30  #initial water level
    timesplit = 60
    xx, yy, tt, points, u_pred_1 = test_mesh_points_and_results(net1, timesplit)
    xx, yy, tt, points, u_pred_2 = test_mesh_points_and_results(net2, timesplit)
    xx, yy, tt, points, u_pred_3 = test_mesh_points_and_results(net3, timesplit)
    xx, yy, tt, points, u_pred_4 = test_mesh_points_and_results(net4, timesplit)
    #e.g.  xx: shape=(100,100,6)  points: shape=(60000,3)  u_pred: shape=(100,100,6,3)  

    # calculate the ground height z
    z1 = 100 * z_func_flat(points).reshape(xx.shape)     # e.g. shape=(60000,1)-->xx.shape=(100,100,6)
    z2 = 100 * z_func_cos_bump(points).reshape(xx.shape)
    z3 = 100 * z_func_cosine_depression(points).reshape(xx.shape)
    z4 = 100 * z_func_tital(points).reshape(xx.shape)

    #get the depth h
    h1, h2, h3, h4 = u_pred_1[:,:,:,0], u_pred_2[:,:,:,0], u_pred_3[:,:,:,0], u_pred_4[:,:,:,0]

    net_rain1 = h1 + z1
    net_rain2 = h2 + z2 - water_level
    net_rain3 = h3 + z3 - water_level
    net_rain4 = h4 + z4 - water_level

    # average of model results
    r1 = np.mean(net_rain1, axis=(0, 1))
    r2 = np.mean(net_rain2, axis=(0, 1))
    r3 = np.mean(net_rain3, axis=(0, 1))
    r4 = np.mean(net_rain4, axis=(0, 1))
    r = [r1, r2, r3, r4]

    #true value
    times = np.linspace(bbox[4], bbox[5], timesplit)
    cum_rain = cum_rain_func(times)
    error = [np.abs(r[i] - cum_rain) for i in range(4)]

    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(10, 6))
    gs = gridspec.GridSpec(2, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    axs = [ax1, ax2, ax3, ax4]
    title_list = ['(a)', '(b)', '(c)', '(d)']


    for i, ax in enumerate(axs):
        cmap = plt.get_cmap('coolwarm')
        ax.plot(times, cum_rain, label="True", color='black', linestyle='solid')
        ax.plot(times, r[i], label="PINN", color='red', linestyle='-.')

        ax.set_xlabel('t (min)', fontsize = 11)
        ax.set_ylabel('h (cm)', fontsize = 11)

        plot_error = True
        ax.legend(loc='upper left', fontsize = 11)
        if plot_error:
            ax_f = ax.twinx()
            ax_f.plot(times, error[i], label="Error", color='purple', linestyle=':')
            ax_f.set_ylabel('Error (cm)', color='purple', fontsize = 11)
            ax_f.tick_params(axis='y', colors='purple')
            from matplotlib.ticker import FuncFormatter
            def sci_formatter(x, pos):
                if x > 0 and x < 1: 
                    return '{:.1e}'.format(x)
            formatter = FuncFormatter(sci_formatter)
            ax_f.yaxis.set_major_formatter(formatter)
           
            ax_f.legend(loc='lower right', fontsize = 11)

        ax.set_title(title_list[i], fontsize = 12)

    #plot the intensity of rainfall
    intensity = np.array([rain_intensity(t) for t in times])
    ax1.plot(times, intensity, label="Intensity", color='blue', linestyle='--')
    ax1.legend(loc='upper left', fontsize = 11)

    plt.subplots_adjust(left=0.1, bottom=0.1, right=0.893, top=0.95, wspace=0.62, hspace=0.43)

    #save figure
    plt.savefig(f"{save_path}/static_rain.jpg", dpi=500)
    
    plt.show()
    
def plot_1_4_cases_slices(save_path,net1,net2,net3,net4):
    """for the cases of 1,2,3,4: flat_rain,cosine_bump_rian,cosine_depression_rain,tidal_rain"""
    water_level = 30  #cm
    timesplit = 6
    xx, yy, tt, points, u_pred_1 = test_mesh_points_and_results(net1,timesplit)
    xx, yy, tt, points, u_pred_2 = test_mesh_points_and_results(net2,timesplit)
    xx, yy, tt, points, u_pred_3 = test_mesh_points_and_results(net3,timesplit)
    xx, yy, tt, points, u_pred_4 = test_mesh_points_and_results(net4,timesplit)
    #e.g.  xx: shape=(100,100,6)  points: shape=(60000,3)  u_pred: shape=(100,100,6,3)  

    u_pred = [u_pred_1, u_pred_2, u_pred_3, u_pred_4]
    z1 = 100 * z_func_flat(points).reshape(xx.shape)     # e.g. shape=(60000,1)-->xx.shape=(100,100,6)
    z2 = 100 * z_func_cos_bump(points).reshape(xx.shape)
    z3 = 100 * z_func_cosine_depression(points).reshape(xx.shape)
    z4 = 100 * z_func_tital(points).reshape(xx.shape)
    z = [z1, z2, z3, z4]
    name = ["flat_rain", "cosine_bump_rian", "cosine_depression_rain", "tidal_rain"]
    

    def plot_single_cases(save_path, name, bbox, xx, yy, tt, z, u_pred, timesplit=6):
        #plot
        fig = plt.figure(figsize=(10, 6))
        axs = fig.subplots(2, 2, subplot_kw={"projection": "3d"})

        title_list = ['(a)', '(b)', '(c)', '(d)']
        cor_label = ['cm','cm/min','cm/min']
        for i in range(3):
            plot_3dheatmap(fig, axs[i//2, i%2], bbox, xx, yy, tt, u_pred[:,:,:, i],
                            timesplit, title=title_list[i], cor_label=cor_label[i])
        
        h_final = u_pred[:,:,:,0][:,:,-1]
        plot_water_level_slice(axs[1,1], xx[:,:,-1], yy[:,:,-1], h_final + z[:,:,-1], title=title_list[-1]) 

        

        plt.subplots_adjust(left=0.1, bottom=0, right=0.9, top=1, wspace=0.36, hspace=0.)

        #save figure
        plt.savefig(f"{save_path}/{name}.jpg",dpi=500)

        plt.show()
    for i in range(4):
        plot_single_cases(save_path, name[i], bbox, xx, yy, tt, z[i], u_pred[i])


def plot_water_level_slice(ax, x, y, wl_pred, title, **plot_kwargs):
    X, Y = x, y

    cmap = plot_kwargs.pop('cmap','rainbow') #cmap='rainbow'
    alpha = plot_kwargs.pop('alpha',0.8) #alpha=0.8,control the transparency 
    

    ax.plot_surface(X, Y, wl_pred, cmap=cmap, alpha=alpha)
    ax.set_xlabel('x (m)', fontsize=11)
    ax.set_ylabel('y (m)', fontsize=11)
    ax.set_zlabel('h(cm)', labelpad=10, fontsize=11)  #lablepad: adjust the zlabel position
    ax.tick_params(axis='both', which='major', labelsize=11)

    ax.view_init(elev=10, azim=45)
    ax.set_zlim(wl_pred.min(), wl_pred.max())
    ax.set_title(title, pad=0, y=0.95, fontsize=12)

def plot_3dheatmap(fig, ax, bbox, xx, yy, zz, vals, time_split=6,
                   title='', xlabel='x (m)', ylabel='y (m)', zlabel='t (min)', cor_label='cm'):

    ax.view_init(elev=10, azim=45)
    norm = plt.Normalize(vmin=vals.min(), vmax=vals.max())  
    for i in range(time_split):
        ax.contourf(xx[:, :, i], yy[:, :, i], vals[:, :, i], offset=zz[0][0][i], cmap="coolwarm", norm=norm)
    ax.set(xlim=(bbox[0], bbox[1]), ylim=(bbox[2], bbox[3]), zlim=(bbox[4], bbox[5]))
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_zlabel(zlabel, fontsize=11)
    
     
    cor = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap="coolwarm"), ax=ax, shrink=0.5, pad=0.06) 

    cor.set_label(cor_label)
    ax.set_title(title,pad=0,y=0.97,fontsize=12)
    ax.tick_params(axis='both', which='major', labelsize=11)
    ax.set_xticks(np.arange(bbox[0], bbox[1]+1,4))   #
    ax.set_yticks(np.arange(bbox[2], bbox[3]+1, 4))



def z_func_flat(points): 
    z = np.zeros_like(points[:,0:1])
    return z

def z_func_cos_bump(points):
    x,y = points[:,0:1],points[:,1:2]
    x_square_add_y_square = x**2+y**2    
    index = np.where(x_square_add_y_square < radius**2)     # points in the unit circle
    z = np.zeros_like(x)                                       # out of the unit circle is 0.
    phi = np.pi/radius**2*x_square_add_y_square[index]
    z[index] = height/2*(1.+np.cos(phi))   # inside the unit circle
    return z

def z_func_cosine_depression(points):
    x, y = points[:,0:1], points[:,1:2]
    x_square_add_y_square = x**2+y**2    
    index = np.where(x_square_add_y_square < radius**2)     # points in the unit circle
    z = np.zeros_like(x)                                       # out of the unit circle is 0.
    phi = np.pi/radius**2*x_square_add_y_square[index]
    z[index] = -height/2*(1.+np.cos(phi))   # inside the unit circle
    return z

def z_func_tital(points):
    x = points[:,0:1]
    y = points[:,1:2]
    z = height*np.cos(np.pi/geom[0][1]*x)*np.cos(np.pi/geom[1][1]*y)
    return z

if __name__ == "__main__":
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    save_path="results"

    # Load models and plot for the 4 static rain cases
    FR_pt = 'runs/ALL_CASES/0-0/50000.pt'
    BR_pt = 'runs/ALL_CASES/1-0/50000.pt'
    DR_pt = 'runs/ALL_CASES/2-0/50000.pt'
    TR_pt = 'runs/ALL_CASES/3-0/50000.pt'

    # Make sure to update 'layers' and 'method' to match your saved model
    net1 = load_model(FR_pt, device, layers=5)
    net2 = load_model(BR_pt, device, layers=5)
    net3 = load_model(DR_pt, device, layers=5)
    net4 = load_model(TR_pt, device, layers=5)

    # Plot the main figure for 4 cases
    plot_1_4_cases_rain(save_path, net1, net2, net3, net4)
    
    # Plot slices if needed
    plot_1_4_cases_slices(save_path, net1, net2, net3, net4)
