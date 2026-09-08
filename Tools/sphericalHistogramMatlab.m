clc,clear

load("SphericalHistogramParser\hist.mat");
load("SphericalHistogramParser\params.mat");

up_colors = readmatrix("SphericalHistogramParser\hotscale.txt");
down_colors = readmatrix("SphericalHistogramParser\grayscale.txt");

set(0,'defaulttextinterpreter','latex')
set(0,'DefaultTextFontname', 'CMU Serif')
set(0,'DefaultAxesFontName', 'CMU Serif')
set(gca,'FontName','cmr12')

n= phi_bins
m = theta_bins
n = double(m);
m = double(n);

r = hist;
minimum_value = max(r,[],"all")


R = 1/n/m
up = sum(r>R,"all")
down = sum(r<=R,"all")

sss = sum(r,"all")

axis equal
hold on
n= phi_bins
m = theta_bins
n = double(m);
m = double(n);
m*n;
sc = 0;
o = 0;

hist_mean = 1/(m*n);
izosphere = 1+hist_mean;
M = 3;
mx = max(r,[],"all");
a = (M-1)/mx;
r = a*r+1;

R = (M-1)/mx/m/n+1;

up = sum(r>R,"all")
down = sum(r<=R,"all")


c_l = 256;
c_u = 256;

cmap_a = gray(c_l);
cmap_b = flip(python_colors(c_u));

%cmap_a = repelem(up_colors,1);
%cmap_b = repelem(down_colors,1);

cmap_a = up_colors
cmap_b = down_colors

cmap = cat(1,cmap_b, cmap_a);
c_l = c_l
c_u = c_u
cmap = parula(256);
% = python_colors(256);


for i = linspace(0,n-1,n)
    if i ~= n
        sc = acos(1-2*i/(n)) - acos(1-2*(i+1)/n);
    else
        sc = acos(1-0/(n)) - acos(1-1/n);
    end
    for j = linspace(0,m-1,m)


        ph1 = ([-1 1 -1 1]+1)*pi/m+j*2*pi/m ;
        th1 = ([1 1 -1 -1]+1)/2*pi/n+i*pi/n-pi/2;
        %th1 = ([1 1 -1 -1]+1)/2*sc+o-pi/2;

        [X,Y,Z] = deal(zeros(4));
        [x1,y1,z1] = sph2cart(ph1,th1,r(i+1,j+1));
        X([6 7 10 11]) = x1;
        Y([6 7 10 11]) = y1;
        Z([6 7 10 11]) = z1;

        pr = r(i+1,j+1);
        a_l = (c_l-1)/(M-1);
        b_l = -(c_l-M)/(M-1);
        index = round(a_l*pr+b_l);
   

        surf(Z,Y,X, 'facecolor',cmap(index,:))
    end
    o = o + sc;
end


clim([0 minimum_value])

barvy = max(r-1,[],"all")*linspace(0,255,255)/255
index = round(a_l*R+b_l);
cmap(index,:) = [1 1 1]
colormap(cmap);
cb = colorbar('TickLabelInterpreter', 'latex')
ticks = cb.Ticks;
cb_pos = cb.Position; % [x, y, width, height]

% Add custom text above the colorbar
annotation('textbox', [cb_pos(1)+3/2*cb_pos(3), cb_pos(2) + cb_pos(4) + 0.02, cb_pos(3), 0.05], ...
    'String', '$\cdot 10^{-3}$', 'Interpreter', 'latex', 'HorizontalAlignment', 'center', ...
    'LineStyle', 'none', 'FontSize', 12);

annotation('textbox', [cb_pos(1)+5.5/4*cb_pos(3), cb_pos(2) + 1/5*cb_pos(4), cb_pos(3), 0.05], ...
    'String', '$n_u$', 'Interpreter', 'latex', 'HorizontalAlignment', 'center', ...
    'LineStyle', 'none', 'FontSize', 12);

tick_labels = arrayfun(@(x) sprintf('%.1f', x*1000), ticks, 'UniformOutput', false);
cb.TickLabels = tick_labels;

% Add a custom label with \cdot 10^3
cb.Label.String = '$n [-]$';
cb.Label.Interpreter = 'latex';
level = 1/m/n

if true
    [x y z] = sphere(32);
    h = surf(R*z, R*y, R*x); 
    set(h, 'FaceAlpha', 0.3, 'edgecolor','Black', 'EdgeAlpha', 0.3, 'FaceColor',"White")
end

p1 = [-2.7 0.0 0.0]
p2 = [5.2 0.0 0.0]


arrow3(p2,p1,'r',0.5,2);
fontsize(12,"points")



xlim([p1(1) p2(1)])
axis off
text(p1(1)+0.1,0,-0.1, "$x$", 'FontSize',12)

set(gcf,"color","w")
set(gcf,'position',[0,0,2500,1600])
view(157.2718,6.1086)

view(165.8809,-8.1064)
campos([13.7935,49.3206,-7.2439])
camva(4.998788208616207)

gcf.Renderer = "painters"
%matlab2tikz('myfile.tex');
fig = gca

%exportgraphics(fig,'spherical_histogram.png','Resolution',1200)
%exportgraphics(fig, 'output.pdf', 'ContentType', 'vector');

function x = python_colors(q)
    % Ensure you have Python integration enabled in MATLAB.
    % Check it with the command: pyenv
    
    % Import the required Python module
    py.importlib.import_module('matplotlib.pyplot');
    py.importlib.import_module('matplotlib.cm');
    
    % Get the 'heat' colormap from matplotlib
    heat_cmap = py.matplotlib.cm.get_cmap('viridis'); % Change 'hot' to 'heat' if using a custom colormap
    
    % Define the number of colors you want in the colormap
    num_colors = q; % Adjust this as needed
    
    % Generate the colormap in RGB format
    rgb = zeros(num_colors, 3); % Preallocate for speed
    part = 1;
    for i = 1:num_colors
        color = heat_cmap((i-1)/part/(num_colors-1)+(part-1)/part); % Normalize index to 0-1 range
        rgb(i, :) = [color{1}, color{2}, color{3}];
    end
    % Apply the colormap to MATLAB  QĚAWQ
    x = rgb;
end


% 
% 
% 
% clc,clear
% 
% load("SphericalHistogramParser\hist.mat")
% load("SphericalHistogramParser\params.mat")
% 
% r = hist{1,1}
% 
% axis equal
% hold on
% n= phi_bins;
% m = theta_bins;
% n = double(m);
% m = double(n);
% m*n
% sc = 0;
% o = 0;
% 
% hist_mean = 1/(m*n);
% izosphere = 1+hist_mean;
% R = 2
% a = (R-1)*m*n;
% r = a*r+1
% up = sum(r>R,"all")
% down = sum(r<=R,"all")
% 
% c_l = down*10
% c_u = up*10
% cmap_a = gray(c_l);
% cmap_b = flip(python_colors(c_u));
% 
% cmap = cat(1,cmap_a, cmap_b);
% colormap(cmap);
% length(cmap)
% 
% for i = linspace(0,n-1,n)
%     if i ~= n
%         sc = acos(1-2*i/(n)) - acos(1-2*(i+1)/n);
%     else
%         sc = acos(1-0/(n)) - acos(1-1/n);
%     end
%     for j = linspace(0,m-1,m)
% 
% 
%         ph1 = ([-1 1 -1 1]+1)*pi/m+j*2*pi/m ;
%         th1 = ([1 1 -1 -1]+1)/2*pi/n+i*pi/n-pi/2;
%         %th1 = ([1 1 -1 -1]+1)/2*sc+o-pi/2;
% 
%         [X,Y,Z] = deal(zeros(4));
%         [x1,y1,z1] = sph2cart(ph1,th1,r(i+1,j+1));
%         X([6 7 10 11]) = x1;
%         Y([6 7 10 11]) = y1;
%         Z([6 7 10 11]) = z1;
% 
%         if r(i+1,j+1) < R
%             pr = r(i+1,j+1);
%             a_l = (c_l-1)/(R-1);
%             b_l = -(c_l-R)/(R-1);
%             index = round(a_l*pr+b_l);
%         else
%             pr = r(i+1,j+1);
%             a_u = c_u/(max(r,[],"all")-R);
%             b_u = c_l-R*c_u/(max(r,[],"all")-R);
%             index = round(a_u*pr+b_u);
% 
%         end
% 
%         surf(Z,Y,X, 'facecolor',cmap(index,:))
%     end
%     o = o + sc;
% end
% 
% if true
%     [x y z] = sphere(128);
%     h = surfl(x, y, z); 
%     set(h, 'FaceAlpha', 0.5, 'edgecolor','none', 'FaceColor',"White")
% end
% 
% view(137,14)
% 
% 
% function x = python_colors(q)
%     % Ensure you have Python integration enabled in MATLAB.
%     % Check it with the command: pyenv
% 
%     % Import the required Python module
%     py.importlib.import_module('matplotlib.pyplot');
%     py.importlib.import_module('matplotlib.cm');
% 
%     % Get the 'heat' colormap from matplotlib
%     heat_cmap = py.matplotlib.cm.get_cmap('gist_heat'); % Change 'hot' to 'heat' if using a custom colormap
% 
%     % Define the number of colors you want in the colormap
%     num_colors = q; % Adjust this as needed
% 
%     % Generate the colormap in RGB format
%     rgb = zeros(num_colors, 3); % Preallocate for speed
%     part = 2;
%     for i = 1:num_colors
%         color = heat_cmap((i-1)/part/(num_colors-1)+(part-1)/part); % Normalize index to 0-1 range
%         rgb(i, :) = [color{1}, color{2}, color{3}];
%     end
%     % Apply the colormap to MATLAB
%     x = rgb;
% end
