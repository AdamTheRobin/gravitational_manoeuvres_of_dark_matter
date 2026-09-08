%% ========================================================================
%  Krychle [-1,1]^3 s rovinnym rezem + hyperbolicka trajektorie (ohnisko v 0)
%  Postupny MATLAB preklad paper/orbit/cube_section.py + paper/orbit/hyperbola.py,
%  parametry odpovidaji 3. bunce paper/orbit/trajectories.ipynb (nejplnejsi
%  ukazka: gradient rezne roviny, popisky pruseciku, baze roviny, ekvicasove
%  body s tecnami rychlosti). Zadne vlastni funkce - jen postupny kod.
%
%  Pozn.: matplotlib verze pouziva rucni zachyceni pixelu platna a alfa-blend
%  (_composite_gradient_plane), aby barevny gradient rezne plochy nemel svy
%  mezi trojuhelniky site. V MATLABu tenhle trik neni potreba - 'patch' s
%  FaceColor='interp' a FaceAlpha resi pruhledny barevny gradient primo.
%  ========================================================================

close all; clear; clc;

%% --- Parametry -------------------------------------------------------
elev_deg = 7.82;
azim_deg = 144.63+180+90;   % = -(130.13 + 90), viz vysvetleni v chatu

deflection_deg = 160;   % rozptylovy uhel delta hyperboly
z_rotation_deg = 30;    % azimut roviny rezu/trajektorie
y_tilt_deg     = 55;    % naklon roviny mimo xy

periapsis                = 0.4;
periapsis_rotation_deg   = -45;   % natoceni osy hyperboly v rovine
mu_grav                  = 1.0;   % gravitacni parametr
n_equal_time_points      = 8;
tangent_length_scale     = 1.5;   % globalni meritko delky VSECH tecnych sipek (in, out, ekvicasove) - 0.5 = poloviccni delka

plane_shape             = 'none';   % 'hexagon' | 'rectangle' | 'none'
plane_grid_resolution   = 140;
plane_alpha             = 0.5;
plane_length            = 5.0;   % rozmer obdelniku roviny podel r_u (jen plane_shape='rectangle')
plane_width             = 3.5;   % rozmer obdelniku roviny podel r_v (jen plane_shape='rectangle')
plane_rotation_deg      = 100;   % natoceni obdelniku v rovine kolem normaly h (jen plane_shape='rectangle')
plane_border_color      = [0 0 0];
plane_border_linewidth  = 1.2;

% steny krychle [-1,1]^3 - kazda ze 6 stran (+-x, +-y, +-z) muze byt
% vyplnena barvou. Color = [r g b] (plne) nebo [r g b alpha] (pruhledne) -
% vychozi alpha=0 (neviditelne), takze nic se nezmeni, dokud nastavis alfu.
% Poradi: +x, -x, +y, -y, +z, -z.
style_cube_faces = { ...
    struct('Color', [0 0 0 0]), ...
    struct('Color', [0 0 0 0]), ...
    struct('Color', [0 0 0 0]), ...
    struct('Color', [0 1 0 0]), ...
    struct('Color', [0 0 1 0]), ...
    struct('Color', [0 0 1 0]) ...
};

% obrys sestiuhelniku (rezu krychle rovinou) - nezavisly na plane_shape,
% kazda ze 6 hran ma vlastni Color/LineWidth/LineStyle
show_hexagon_outline = true;
style_hexagon_edges = { ...
    struct('Color', [0 0 0 0.1], 'LineWidth', 1.0, 'LineStyle', '-'), ...
    struct('Color', [0 0 0 0.1], 'LineWidth', 1.0, 'LineStyle', '--'), ...
    struct('Color', [0 0 0 0.1], 'LineWidth', 1.0, 'LineStyle', '-'), ...
    struct('Color', [0 0 0 0.1], 'LineWidth', 1.0, 'LineStyle', '--'), ...
    struct('Color', [0 0 0 0.1], 'LineWidth', 1.0, 'LineStyle', '-'), ...
    struct('Color', [0 0 0 0.1], 'LineWidth', 1.0, 'LineStyle', '--') ...
};

% vrcholy sestiuhelniku (prusecikove body rezu s hranami krychle)
show_hexagon_vertices = false;
style_hexagon_vertices = struct('Color', [1 0 0], 'Size', 30, 'Marker', 'o');

% 4 stylovatelne kategorie linek krychle (kazda ma vlastni Color/LineWidth/LineStyle):
%   Near     - nerozriznute hrany krychle na strane rezne roviny blize kamere
%   Far      - nerozriznute hrany krychle na strane rezne roviny dal od kamery
%   Border 1 - obvodove (cut) segmenty na "front" strane rezu (na >= 0, viz nize)
%   Border 2 - obvodove (cut) segmenty na "back" strane rezu (na < 0, viz nize)
% Color muze byt [r g b] nebo [r g b alpha] - ve druhem pripade se pouzije
% pruhlednost linky (MATLAB Line podporuje RGBA v Color).
style_near    = struct('Color', [0 0 0], 'LineWidth', 0.5, 'LineStyle', '-');
style_far     = struct('Color', [0 0 0 0.35], 'LineWidth', 0.5, 'LineStyle', '--');
style_border1 = struct('Color', [0 0 0], 'LineWidth', 0.5, 'LineStyle', '-');
style_border2 = struct('Color', [0 0 0], 'LineWidth', 0.5, 'LineStyle', '-');

% cary "od steny ke stene" pres oba prusecikove body trajektorie (vstup/vystup
% z krychle), ve smeru globalnich os X/Y/Z - kazda ze 6 (3 osy x 2 body)
% ma vlastni Color/LineWidth/LineStyle
style_in_x  = struct('Color', [0 0 0 0], 'LineWidth', 1, 'LineStyle', '-.');    % vstupni bod (nu_neg)
style_in_y  = struct('Color', [0 0 0 0], 'LineWidth', 1, 'LineStyle', '-.');
style_in_z  = struct('Color', [0 0 0 0], 'LineWidth', 1, 'LineStyle', '-.');
style_out_x = struct('Color', [0 0 0 0], 'LineWidth', 1, 'LineStyle', '-.');    % vystupni bod (nu_pos)
style_out_y = struct('Color', [0 0 0 0], 'LineWidth', 1, 'LineStyle', '-.');
style_out_z = struct('Color', [0 0 0 0], 'LineWidth', 1, 'LineStyle', '-.');

% cary ve smeru lokalni baze roviny (e_u, e_v, h) - vypnute
draw_basis_cross_lines = false;
style_basis_u = struct('Color', [255 140 0] / 255, 'LineWidth', 1, 'LineStyle', '-.');   % smer e_u (periapsium)
style_basis_v = struct('Color', [0 128 128] / 255, 'LineWidth', 1, 'LineStyle', '-.');   % smer e_v
style_basis_h = struct('Color', [128 0 128] / 255, 'LineWidth', 1, 'LineStyle', '-.');   % smer h (plane_n)

label_font_size = 17;   % velikost vsech textovych popisku (r_in/r_out, p, baze, osy) v bodech - vse LaTeX

% posun kazdeho popisku vuci jeho ukotvenemu bodu (ve svetovych souradnicich
% [dx, dy, dz]) - takhle se s nimi da nezavisle "hnout" bez ohledu na pohled
label_offset_r_in    = [0.50, 0.00, 0.20];
label_offset_r_out   = [0.15, 0.05, -0.15];
label_offset_p       = [0.05, 0.05, 0.05];
label_offset_basis_u = [0.15, 0.05, -0.10];   % popisek u e_u (p-hat)
label_offset_basis_h = [0.05, 0.05, 0.10];   % popisek u h (normala)
label_offset_basis_v = [0.00, 0.05, 0.00];   % popisek u e_v (b-hat)
label_offset_axis_x  = [0.20, 0.05, 0.05];
label_offset_axis_y  = [0.05, 0.05, 0.05];
label_offset_axis_z  = [0.05, 0.00, 0.1];

% souradnicove osy X/Y/Z - referencni pomlckovane cary pres pocatek, mirne
% prodlouzene za hranici krychle [-1,1]^3 (viz axis_overshoot)
show_coordinate_axes = true;
axis_overshoot   = 0.3;    % o kolik presahnou hranici krychle (ve svetovych jednotkach)
axis_label_size  = label_font_size;

% kazda osa (cara + jeji hlavicka) ma vlastni Color/LineWidth/LineStyle
style_axis_x = struct('Color', [0 0 0 1], 'LineWidth', 0.2, 'LineStyle', '-.');
style_axis_y = struct('Color', [0 0 0 1], 'LineWidth', 0.2, 'LineStyle', '-.');
style_axis_z = struct('Color', [0 0 0 1], 'LineWidth', 0.2, 'LineStyle', '-.');

% "kulata" (kuzelova) hlavice na kladnem konci kazde osy X/Y/Z
show_axis_arrowheads   = true;
axis_arrow_length_frac = 0.1;   % podil delky poloosy (axis_len), ktery zabira kuzel
axis_arrow_radius_frac = 0.1;    % polomer zakladny kuzelu jako podil jeho delky
axis_arrow_n_sides     = 16;     % pocet segmentu kuzele (vyssi = hladsi/kulatejsi)

axis_x_positive_extra = 0.1;   % o kolik se navic prodlouzi JEN kladna strana osy x (svetove jednotky)
axis_y_positive_extra = 0.5;   % o kolik se navic prodlouzi JEN kladna strana osy y (svetove jednotky)
axis_z_positive_extra = 0.2;   % o kolik se navic prodlouzi JEN kladna strana osy z (svetove jednotky)

% hyperbola: bud cela krivka, nebo jen 2 koncove body + primo spojujici tetiva
hyperbola_display_mode = 'curve';   % 'curve' | 'chord'

% samostatne prepinace jednotlivych casti - kazdy nezavisly na ostatnich
show_hyperbola_curve      = false;    % hlavni vypinac cary trajektorie (curve/chord dle hyperbola_display_mode)
show_hyperbola_inside_box = false;    % cast trajektorie MEZI vstupnim a vystupnim bodem (uvnitr krychle)
show_hyperbola_outside_box = false;  % cast trajektorie ZA hranou krychle na obou koncich, az skoro k asymptote
hyperbola_outside_reach   = 0.97;    % jak blizko k asymptote (podil nu_inf) se "venkovni" cast dokresli
show_periapsis      = false;    % bod periapsia + popisek p
show_orbital_basis  = false;    % baze roviny trajektorie (e_u, e_v, h) - sipky + popisky
show_equal_time_points = true; % ekvicasove body na hyperbole (KROME start/konec) + jejich tecny rychlosti
show_asymptotes = false;   % tecne poloprimky z r_in/r_out ven z krychle (drive kresleny vzdy, bez ohledu na box)

% ohnisko (pocatek) - bud jednoduchy cerny bod, nebo texturovana "sun" bitmapa
% (billboard - vzdy natoceny celem ke kamere), s bilym pozadim prevedenym na
% pruhlednost (alpha = 1 - min(R,G,B), tj. cim blize bile tim pruhlednejsi)
focus_marker_style = 'sun_image';   % 'dot' | 'sun_image'
sun_image_path = fullfile(fileparts(mfilename('fullpath')), 'sun.jpg');
sun_image_size = 0.35;   % prumer billboardu ve svetovych jednotkach

color_hyperbola  = [31 119 180] / 255;    % tab:blue
color_lime       = [0 1 0];
color_crimson    = [220 20 60] / 255;
color_darkviolet = [148 0 211] / 255;
color_darkorange = [255 140 0] / 255;
color_purple     = [128 0 128] / 255;
color_teal       = [0 128 128] / 255;

% design trajektorie, tecnych sipek (fialove ekvicasove i vstupni/vystupni)
% a bodu (nodes) na hyperbole - kazdy nezavisly
style_trajectory    = struct('Color', color_hyperbola, 'LineWidth', 2, 'LineStyle', '-');
style_tangent_equal = struct('Color', color_darkviolet, 'LineWidth', 2);   % fialove tecny rychlosti
style_equal_nodes   = struct('Color', color_darkviolet, 'Size', 25, 'Marker', 'o');   % body na hyperbole
style_tangent_in    = struct('Color', color_lime, 'LineWidth', 3);        % tecna dovnitr (vstup)
style_tangent_out   = struct('Color', color_crimson, 'LineWidth', 3);     % tecna ven (vystup)

% marker (node) vstupniho a vystupniho bodu trajektorie (r_in, r_out) - kazdy
% nezavisly (Color/Size/Marker/EdgeColor/EdgeLineWidth)
style_node_in  = struct('Color', 'red', 'Size', 60, 'Marker', 'o', ...
    'EdgeColor', 'black', 'EdgeLineWidth', 1);
style_node_out = struct('Color', 'red', 'Size', 60, 'Marker', 'o', ...
    'EdgeColor', 'black', 'EdgeLineWidth', 1);
% poradi vykreslovani (SortMethod='childorder', viz vyse) - kam se marker
% posune po nakresleni: 'top' = vzdy navrch pres vse ostatni, 'bottom' = vzdy
% pod vsim, 'normal' = necha se tak, jak vychazi z poradi volani v kodu
node_in_zorder  = 'top';
node_out_zorder = 'top';

% sipky "sily do centra" - miri z bodu (ekvicasove + in/out) smerem k
% pocatku, delka ~ 1/r^2 (Newtonova gravitace), normovana na nejvetsi
% hodnotu 1/r^2 mezi vsemi temito body (analogicky k max_speed u tecen)
show_force_vectors = false;
force_scale = 1;   % globalni meritko delky sipek sily (jako tangent_length_scale, ale zvlast pro sipky sily)
style_force = struct('Color', [0.2 0.2 0.2], 'LineWidth', 2);

% "kulate" 3D sipky (care + plna kuzelova hlavice, stejna technika jako u
% hlavicek os X/Y/Z) - tecne sipky a vektory baze roviny maji KAZDA svou
% nezavislou sadu parametru. quiver3 ma nespolehlive vykreslovani hlavicky
% pro jednotlive (nebatchovane) vektory - nekdy hlavicka nezobrazi vubec,
% bez ohledu na poradi vykresleni.
tangent_arrow_style            = 'round';   % 'round' | 'quiver' (quiver = puvodni, nespolehlivy hrot)
tangent_arrow_head_length_frac = 0.2;      % podil celkove delky sipky, ktery zabira kuzelova hlavice
tangent_arrow_head_radius_frac = 0.5;       % polomer zakladny kuzelu jako podil delky hlavice
tangent_arrow_n_sides          = 16;        % pocet segmentu kuzele (vyssi = hladsi/kulatejsi)

basis_arrow_style            = 'round';   % 'round' | 'quiver'
basis_arrow_head_length_frac = 0.25;
basis_arrow_head_radius_frac = 0.4;
basis_arrow_n_sides          = 16;

display_mode = "ELSE";
if display_mode == "geometric"
    show_hyperbola_curve      = true;    % hlavni vypinac cary trajektorie (curve/chord dle hyperbola_display_mode)
    show_hyperbola_inside_box = true;
    show_orbital_basis  = true;
    show_equal_time_points = false;
elseif display_mode == "debug"
    how_hyperbola_curve      = true;    % hlavni vypinac cary trajektorie (curve/chord dle hyperbola_display_mode)
    show_hyperbola_inside_box = true;
    show_orbital_basis  = true;
    show_equal_time_points = true;
    show_hyperbola_curve      = true;    % hlavni vypinac cary trajektorie (curve/chord dle hyperbola_display_mode)
    show_hyperbola_inside_box = true;
else
    show_hexagon_outline = false;
end

%% --- Krychle: vrcholy a hrany -----------------------------------------
[vx, vy, vz] = ndgrid([-1 1], [-1 1], [-1 1]);
vertices = [vx(:), vy(:), vz(:)];               % 8x3

edge_list = zeros(0, 2);
for i = 1:8
    for j = i+1:8
        if nnz(vertices(i, :) ~= vertices(j, :)) == 1
            edge_list(end+1, :) = [i, j]; %#ok<SAGROW>
        end
    end
end

%% --- Rovina rezu: normala + lokalni baze (e_u, e_v, plane_n) ----------
theta = deg2rad(y_tilt_deg);
phi   = deg2rad(z_rotation_deg);

Ry = [cos(theta), 0, sin(theta); 0, 1, 0; -sin(theta), 0, cos(theta)];
Rz = [cos(phi), -sin(phi), 0; sin(phi), cos(phi), 0; 0, 0, 1];
R  = Rz * Ry;

e_u     = (R * [1; 0; 0])';
e_v     = (R * [0; 1; 0])';
plane_n = (R * [0; 0; 1])';    % stejna normala jako cube_section.plane_normal

% argument periapsia - natoceni (e_u, e_v) v rovine, nezavisle na orientaci roviny
if periapsis_rotation_deg ~= 0
    a_rot   = deg2rad(periapsis_rotation_deg);
    e_u_new =  cos(a_rot) * e_u + sin(a_rot) * e_v;
    e_v_new = -sin(a_rot) * e_u + cos(a_rot) * e_v;
    e_u = e_u_new;
    e_v = e_v_new;
end

%% --- Rez krychle rovinou: pruseciky + front/back segmenty -------------
intersections_raw = zeros(0, 3);
cut_front_int = zeros(0, 3);  cut_front_vert = zeros(0, 3);
cut_back_int  = zeros(0, 3);  cut_back_vert  = zeros(0, 3);
cut_edge_mask = false(size(edge_list, 1), 1);

for k = 1:size(edge_list, 1)
    va = vertices(edge_list(k, 1), :);
    vb = vertices(edge_list(k, 2), :);
    na = dot(plane_n, va);
    nb = dot(plane_n, vb);
    denom = nb - na;
    if abs(denom) < 1e-12
        continue   % hrana rovnobezna s rovinou
    end
    t = -na / denom;
    if t < -1e-9 || t > 1 + 1e-9
        continue   % prusecik mimo usecku hrany
    end
    t = min(max(t, 0), 1);
    p_hit = va + t * (vb - va);

    intersections_raw(end+1, :) = p_hit; %#ok<SAGROW>
    cut_edge_mask(k) = true;

    if na >= 0
        front_vertex = va; back_vertex = vb;
    else
        front_vertex = vb; back_vertex = va;
    end
    cut_front_int(end+1, :)  = p_hit;        %#ok<SAGROW>
    cut_front_vert(end+1, :) = front_vertex; %#ok<SAGROW>
    cut_back_int(end+1, :)   = p_hit;        %#ok<SAGROW>
    cut_back_vert(end+1, :)  = back_vertex;  %#ok<SAGROW>
end

intersections = unique(round(intersections_raw, 9), 'rows');

%% --- Usporadany hexagon (pro plochu) + lokalni polygon (pro orez hyperboly)
centroid3 = mean(intersections, 1);
ref = [1, 0, 0];
if abs(plane_n(1)) >= 0.9
    ref = [0, 1, 0];
end
u_plot = cross(plane_n, ref);  u_plot = u_plot / norm(u_plot);
v_plot = cross(plane_n, u_plot);

rel = intersections - centroid3;
angles_plot = atan2(rel * v_plot', rel * u_plot');
[~, order_plot] = sort(angles_plot);
poly3d = intersections(order_plot, :);          % usporadany hexagon (3D) - urcuje jen stred vykreslene roviny

% baze obdelniku roviny (r_u, r_v) - (u_plot, v_plot) otocene o plane_rotation_deg
% kolem normaly h (plane_n), nezavisle na periapsis_rotation_deg hyperboly
rot_h = deg2rad(plane_rotation_deg);
r_u =  cos(rot_h) * u_plot + sin(rot_h) * v_plot;
r_v = -sin(rot_h) * u_plot + cos(rot_h) * v_plot;

if strcmp(plane_shape, 'rectangle')
    view_extent = max(max(plane_length, plane_width) / 2, 1.5);   % osy musi zabrat i obdelnik, ne jen krychli [-1,1]^3
else
    view_extent = 1.5;   % staci na krychli [-1,1]^3 - hexagon uvnitr ni cely lezi
end
max_axis_positive_extra = max([axis_x_positive_extra, axis_y_positive_extra, axis_z_positive_extra]);
view_extent = max(view_extent, 1 + axis_overshoot + max_axis_positive_extra + 0.2);   % misto i pro prodlouzene kladne osy a jejich hlavicky

local_pts = [intersections * e_u', intersections * e_v'];   % v ROTOVANE bazi (periapsis_rotation_deg)
centroid_local2 = mean(local_pts, 1);
rel_local = local_pts - centroid_local2;
angles_local = atan2(rel_local(:, 2), rel_local(:, 1));
[~, order_local] = sort(angles_local);
polygon_local = local_pts(order_local, :);       % pro inpolygon pri orezu true anomaly

%% --- Tvar hyperboly a rozsah true anomaly na hranach krychle (bisekci) -
delta = deg2rad(deflection_deg);
ecc     = 1 / sin(delta / 2);
a_orbit = periapsis / (ecc - 1);
p_orbit = a_orbit * (ecc^2 - 1);
nu_inf  = acos(-1 / ecc);

signs_nu = [-1, 1];   % [nu_neg, nu_pos]
nu_edges = zeros(1, 2);
for idx = 1:2
    sgn = signs_nu(idx);
    lo = 0.0;
    hi = sgn * nu_inf * (1 - 1e-9);
    for iter = 1:60
        mid = (lo + hi) / 2;
        r_mid = p_orbit / (1 + ecc * cos(mid));
        inside = inpolygon(r_mid * cos(mid), r_mid * sin(mid), polygon_local(:, 1), polygon_local(:, 2));
        if inside
            lo = mid;
        else
            hi = mid;
        end
    end
    nu_edges(idx) = lo;
end
nu_neg = nu_edges(1);
nu_pos = nu_edges(2);

%% --- Body trajektorie (od jedne hrany krychle po druhou) --------------
n_points = 400;
nu = linspace(nu_neg, nu_pos, n_points);
r  = p_orbit ./ (1 + ecc * cos(nu));
x_local = r .* cos(nu);
y_local = r .* sin(nu);
traj_points = x_local' * e_u + y_local' * e_v;    % (400,3), periapsium na +e_u

% "venkovni" useky trajektorie za hranou krychle na obou koncich (nepovinne,
% viz show_hyperbola_outside_box) - od vstupniho/vystupniho bodu dal smerem
% k asymptote, az po hyperbola_outside_reach * nu_inf
nu_out_neg = -nu_inf * hyperbola_outside_reach;
nu_out_pos =  nu_inf * hyperbola_outside_reach;

nu_before = linspace(nu_out_neg, nu_neg, n_points);
r_before  = p_orbit ./ (1 + ecc * cos(nu_before));
traj_before = (r_before .* cos(nu_before))' * e_u + (r_before .* sin(nu_before))' * e_v;

nu_after = linspace(nu_pos, nu_out_pos, n_points);
r_after  = p_orbit ./ (1 + ecc * cos(nu_after));
traj_after = (r_after .* cos(nu_after))' * e_u + (r_after .* sin(nu_after))' * e_v;

%% --- Cas pruletu mezi pruseciky (hyperbolicka Keplerova rovnice) ------
n_mean = sqrt(mu_grav / a_orbit^3);
F_neg = 2 * atanh(sqrt((ecc - 1) / (ecc + 1)) * tan(nu_neg / 2));
F_pos = 2 * atanh(sqrt((ecc - 1) / (ecc + 1)) * tan(nu_pos / 2));
M_neg = ecc * sinh(F_neg) - F_neg;
M_pos = ecc * sinh(F_pos) - F_pos;
t1 = M_neg / n_mean;
t2 = M_pos / n_mean;
flight_dt = t2 - t1;

%% --- Ekvicasove body (rovnomerne v case, ne v uhlu nu) -----------------
ts = linspace(t1, t2, n_equal_time_points);
Ms = ts * n_mean;
Fs = zeros(size(Ms));
for i = 1:numel(Ms)
    M = Ms(i);
    if M == 0
        F = 0;
    else
        F = sign(M) * log(2 * abs(M) / ecc + 1.8);   % pocatecni odhad (Prussing & Conway)
    end
    for iter = 1:100
        f  = ecc * sinh(F) - F - M;
        fp = ecc * cosh(F) - 1;
        dF = f / fp;
        F  = F - dF;
        if abs(dF) < 1e-12
            break
        end
    end
    Fs(i) = F;
end
nus_et = 2 * atan(sqrt((ecc + 1) / (ecc - 1)) * tanh(Fs / 2));
rs_et  = p_orbit ./ (1 + ecc * cos(nus_et));
x_et = rs_et .* cos(nus_et);
y_et = rs_et .* sin(nus_et);
et_points = x_et' * e_u + y_et' * e_v;

tangent_dirs_local = zeros(n_equal_time_points, 2);
for i = 1:n_equal_time_points
    nu_i = nus_et(i);
    r_i  = rs_et(i);
    dr_i = ecc * sin(nu_i) * r_i^2 / p_orbit;
    tv = [dr_i * cos(nu_i) - r_i * sin(nu_i), dr_i * sin(nu_i) + r_i * cos(nu_i)];
    tangent_dirs_local(i, :) = tv / norm(tv);
end
et_tangents = tangent_dirs_local(:, 1) * e_u + tangent_dirs_local(:, 2) * e_v;
et_speeds   = sqrt(mu_grav * (2 ./ rs_et + 1 / a_orbit));       % vis-viva

base_len  = 0.3 * max(abs(traj_points(:)));
max_speed = max(et_speeds);

%% --- Tecne vektory na koncich trajektorie (dovnitr / ven) --------------
r_ends = sqrt(sum(traj_points([1, end], :).^2, 2));
endpoint_speeds = sqrt(mu_grav * (2 ./ r_ends + 1 / a_orbit));

tangent_local_all = zeros(2, 2);   % outward smer, jeden radek na konec
for idx = 1:2
    nu_e = nu_edges(idx);
    r_e  = p_orbit / (1 + ecc * cos(nu_e));
    dr_e = ecc * sin(nu_e) * r_e^2 / p_orbit;
    tv = [dr_e * cos(nu_e) - r_e * sin(nu_e), dr_e * sin(nu_e) + r_e * cos(nu_e)];
    tv = tv / norm(tv);
    tangent_local_all(idx, :) = signs_nu(idx) * tv;   % outward
end
inward_start_local = -tangent_local_all(1, :);   % vstupni bod (nu_neg): tecna dovnitr
outward_end_local  =  tangent_local_all(2, :);   % vystupni bod (nu_pos): tecna ven

len_start = base_len * (endpoint_speeds(1) / max_speed) * tangent_length_scale;
len_end   = base_len * (endpoint_speeds(2) / max_speed) * tangent_length_scale;

d_start = (inward_start_local(1) * e_u + inward_start_local(2) * e_v) * len_start;
d_end   = (outward_end_local(1)  * e_u + outward_end_local(2)  * e_v) * len_end;

%% --- Asymptoty (tecne poloprimky z hrany krychle, zadne zalomeni) -----
seg_length = 0.5 * max(sqrt(sum(polygon_local.^2, 2)));
asym_segments = cell(1, 2);
for idx = 1:2
    nu_e = nu_edges(idx);
    r_e  = p_orbit / (1 + ecc * cos(nu_e));
    point_local     = [r_e * cos(nu_e), r_e * sin(nu_e)];
    direction_local = tangent_local_all(idx, :);
    end_local = point_local + seg_length * direction_local;
    seg_local = [point_local; end_local];
    asym_segments{idx} = seg_local(:, 1) * e_u + seg_local(:, 2) * e_v;
end

%% --- Baze roviny (pro show_basis) --------------------------------------
basis_length = 0.5 * max(abs(traj_points(:)));

%% --- Kamera / pohled (stejny vzorec jako cube_section.camera_view_direction)
elev_r = deg2rad(elev_deg);
azim_r = deg2rad(azim_deg);
view_dir = [cos(elev_r) * cos(azim_r), cos(elev_r) * sin(azim_r), sin(elev_r)];
front_is_near = dot(plane_n, view_dir) >= 0;

% obvodove (cut) segmenty: styl (Border 1 = front / Border 2 = back) je dan
% pevne stranou rezne roviny (viz cut_front_*/cut_back_* vyse), ale POREADI
% vykresleni (pred/po rovine) se pořád urcuje podle SKUTECNE hloubky stredu
% segmentu vuci kamere (projekce na view_dir) - kazda kategorie tak muze mit
% cast segmentu v "near" i "far" kresebne fazi, coz zajistuje spravne
% prolinani s poloprusvitnou rovinou bez ohledu na natoceni pohledu.
n_border1 = size(cut_front_int, 1);
n_border2 = size(cut_back_int, 1);
cut_seg_int   = [cut_front_int;  cut_back_int];
cut_seg_vert  = [cut_front_vert; cut_back_vert];
cut_seg_color = [repmat(style_border1.Color, n_border1, 1); repmat(style_border2.Color, n_border2, 1)];
cut_seg_width = [repmat(style_border1.LineWidth, n_border1, 1); repmat(style_border2.LineWidth, n_border2, 1)];
cut_seg_style = [repmat({style_border1.LineStyle}, n_border1, 1); repmat({style_border2.LineStyle}, n_border2, 1)];
cut_seg_is_near = ((cut_seg_int + cut_seg_vert) / 2) * view_dir' >= 0;

%% ========================================================================
%  Vykresleni
%  ========================================================================
fig = figure('Color', 'white', 'Position', [100, 100, 1200, 800]);
ax = axes(fig);
hold(ax, 'on');
axis(ax, [-view_extent view_extent -view_extent view_extent -view_extent view_extent]);
daspect(ax, [1 1 1]);
ax.Projection = 'orthographic';   % perspektiva by rovinne utvary opticky krivila
% MATLAB defaultne radi vykreslovani podle skutecne 3D hloubky (SortMethod='depth'),
% coz je pro tenhle skript spatne - cely je navrzeny na rucnim poradi kresleni
% (stejne jako puvodni Python s computed_zorder=False, viz pozn. v hlavicce souboru):
% far hrany -> rovina -> near hrany -> krivka -> tecne sipky atd. Kdyz jsou dva
% objekty skoro ve stejne hloubce (napr. tecna sipka prilehla ke krivce), 'depth'
% rezim je vykresli nekonzistentne (blika/mizi hrot sipky, spatne poradi). 'childorder'
% kresli presne v poradi volani (malirsky algoritmus), coz odpovida zamyslenemu navrhu.
ax.SortMethod = 'childorder';
view(ax, view_dir);               % primo smer kamery - obejde rozdil v az/el konvenci MATLAB vs matplotlib
axis(ax, 'off');
set(ax, 'Color', 'none');

% --- souradnicove osy X/Y/Z (referencni, mirne za hranici krychle) --------
if show_coordinate_axes
    axis_len = 1 + axis_overshoot;
    coord_axis_dirs = {[1 0 0], [0 1 0], [0 0 1]};
    coord_axis_labels = {'$x$', '$y$', '$z$'};
    coord_axis_label_offsets = {label_offset_axis_x, label_offset_axis_y, label_offset_axis_z};
    axis_pos_len = [axis_len + axis_x_positive_extra, axis_len + axis_y_positive_extra, ...
                    axis_len + axis_z_positive_extra];   % jen kladne strany jsou delsi
    coord_axis_styles = {style_axis_x, style_axis_y, style_axis_z};
    for i = 1:3
        st_axis = coord_axis_styles{i};
        d = coord_axis_dirs{i} * axis_pos_len(i);      % kladny konec (tip + hlavicka)
        neg_end = -coord_axis_dirs{i} * axis_len;      % zaporny konec - beze zmeny
        plot3(ax, [neg_end(1), d(1)], [neg_end(2), d(2)], [neg_end(3), d(3)], ...
            'Color', st_axis.Color, 'LineWidth', st_axis.LineWidth, ...
            'LineStyle', st_axis.LineStyle);
        o = coord_axis_label_offsets{i};
        text(ax, d(1) + o(1), d(2) + o(2), d(3) + o(3), coord_axis_labels{i}, ...
            'Interpreter', 'latex', 'FontSize', axis_label_size, 'Color', 'k');

        if show_axis_arrowheads
            dir_u = coord_axis_dirs{i};   % uz jednotkovy vektor
            head_len = axis_arrow_length_frac * axis_len;
            head_rad = axis_arrow_radius_frac * head_len;
            tip       = d;
            base_ctr  = d - head_len * dir_u;

            ref = [1, 0, 0];
            if abs(dir_u(1)) >= 0.9
                ref = [0, 1, 0];
            end
            u_perp = cross(dir_u, ref); u_perp = u_perp / norm(u_perp);
            v_perp = cross(dir_u, u_perp);

            cone_theta  = linspace(0, 2 * pi, axis_arrow_n_sides + 1);
            base_circle = base_ctr + head_rad * (cos(cone_theta)' * u_perp + sin(cone_theta)' * v_perp);

            cone_vertices = [tip; base_circle];
            cone_faces = zeros(axis_arrow_n_sides, 3);
            for s = 1:axis_arrow_n_sides
                cone_faces(s, :) = [1, s + 1, s + 2];
            end
            patch(ax, 'Vertices', cone_vertices, 'Faces', cone_faces, ...
                'FaceColor', st_axis.Color(1:3), 'EdgeColor', 'none');
        end
    end
end

% --- steny krychle (vyplnene plochy +-x, +-y, +-z) -------------------------
% kresli se jako uplne prvni (pozadi boxu) - hrany/rovina/trajektorie jdou navrch
cube_face_verts = { ...
    [1 -1 -1; 1 1 -1; 1 1 1; 1 -1 1], ...      % x = +1
    [-1 -1 -1; -1 1 -1; -1 1 1; -1 -1 1], ...  % x = -1
    [-1 1 -1; 1 1 -1; 1 1 1; -1 1 1], ...      % y = +1
    [-1 -1 -1; 1 -1 -1; 1 -1 1; -1 -1 1], ...  % y = -1
    [-1 -1 1; 1 -1 1; 1 1 1; -1 1 1], ...      % z = +1
    [-1 -1 -1; 1 -1 -1; 1 1 -1; -1 1 -1] ...   % z = -1
};
for f = 1:6
    fcol = style_cube_faces{f}.Color;
    if numel(fcol) == 4 && fcol(4) == 0
        continue   % neviditelna (alpha 0) - preskocit
    end
    verts = cube_face_verts{f};
    face_args = {'FaceColor', fcol(1:3), 'EdgeColor', 'none'};
    if numel(fcol) == 4
        face_args = [face_args, {'FaceAlpha', fcol(4)}]; %#ok<AGROW>
    end
    patch(ax, 'Vertices', verts, 'Faces', [1 2 3 4], face_args{:});
end

% --- far hrany krychle (nerozriznute, dal od kamery) + back cut segmenty --
for k = 1:size(edge_list, 1)
    if cut_edge_mask(k)
        continue
    end
    va = vertices(edge_list(k, 1), :);
    vb = vertices(edge_list(k, 2), :);
    midpoint_near = (dot(plane_n, (va + vb) / 2) >= 0) == front_is_near;
    if midpoint_near
        continue   % near hrany se kresli az po rovine (niz)
    end
    plot3(ax, [va(1), vb(1)], [va(2), vb(2)], [va(3), vb(3)], ...
        'Color', style_far.Color, 'LineWidth', style_far.LineWidth, 'LineStyle', style_far.LineStyle);
end
for i = 1:size(cut_seg_int, 1)
    if cut_seg_is_near(i)
        continue   % near segmenty se kresli az po rovine (niz)
    end
    p1 = cut_seg_int(i, :); p2 = cut_seg_vert(i, :);
    plot3(ax, [p1(1), p2(1)], [p1(2), p2(2)], [p1(3), p2(3)], ...
        'Color', cut_seg_color(i, :), 'LineWidth', cut_seg_width(i), 'LineStyle', cut_seg_style{i});
end

% --- barevna rovina (gradient podle skutecne Z) - hexagon / obdelnik / nic -
% poly3d/polygon_local (hexagon rezu krychle) se pro orez hyperboly (viz vyse)
% pouzivaji vzdy, bez ohledu na plane_shape - ten uz rozhoduje jen o tom, JAK
% (a jestli vubec) se samotna barevna plocha vykresli.
blues_lut = [247 251 255; 222 235 247; 198 219 239; 158 202 225; 107 174 214; ...
             66 146 198; 33 113 181; 8 81 156; 8 48 107] / 255;
cmap_blues   = interp1(linspace(0, 1, size(blues_lut, 1)), blues_lut, linspace(0, 1, 256));
cmap_blues_r = flipud(cmap_blues);   % "Blues_r" - obraceny LUT

switch plane_shape
    case 'hexagon'
        % presny tvar pruniku roviny s krychli (oriznuto pres inpolygon)
        local_grid = [(poly3d - centroid3) * u_plot', (poly3d - centroid3) * v_plot'];
        lo = min(local_grid); hi = max(local_grid);
        [gu, gv] = meshgrid(linspace(lo(1), hi(1), plane_grid_resolution), ...
                             linspace(lo(2), hi(2), plane_grid_resolution));
        grid_pts = [gu(:), gv(:)];
        inside_mask = inpolygon(grid_pts(:, 1), grid_pts(:, 2), local_grid(:, 1), local_grid(:, 2));
        grid_pts = grid_pts(inside_mask, :);

        all_local = [local_grid; grid_pts];   % vrcholy hexagonu prvni -> cisty okraj
        tri = delaunay(all_local(:, 1), all_local(:, 2));
        all_3d = centroid3 + all_local(:, 1) * u_plot + all_local(:, 2) * v_plot;

        patch(ax, 'Vertices', all_3d, 'Faces', tri, 'FaceVertexCData', all_3d(:, 3), ...
            'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceAlpha', plane_alpha);
        colormap(ax, cmap_blues_r);

        loop = [poly3d; poly3d(1, :)];
        plot3(ax, loop(:, 1), loop(:, 2), loop(:, 3), 'Color', plane_border_color, ...
            'LineWidth', plane_border_linewidth);

    case 'rectangle'
        % obdelnik plane_length x plane_width kolem stredu rezu (centroid3,
        % ktery lezi v pocatku), v bazi (r_u, r_v) - tj. (u_plot, v_plot)
        % otocene o plane_rotation_deg kolem normaly h.
        [gu, gv] = meshgrid(linspace(-plane_length/2, plane_length/2, plane_grid_resolution), ...
                             linspace(-plane_width/2, plane_width/2, plane_grid_resolution));
        all_local = [gu(:), gv(:)];
        tri = delaunay(all_local(:, 1), all_local(:, 2));
        all_3d = centroid3 + all_local(:, 1) * r_u + all_local(:, 2) * r_v;

        patch(ax, 'Vertices', all_3d, 'Faces', tri, 'FaceVertexCData', all_3d(:, 3), ...
            'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceAlpha', plane_alpha);
        colormap(ax, cmap_blues_r);

    case 'none'
        % nic se nekresli - jen hexagon/polygon_local pro orez hyperboly (viz vyse)
end

% --- obrys sestiuhelniku (kazda hrana vlastnim stylem) --------------------
if show_hexagon_outline
    n_hex = size(poly3d, 1);
    for e = 1:n_hex
        p1 = poly3d(e, :);
        p2 = poly3d(mod(e, n_hex) + 1, :);
        st = style_hexagon_edges{min(e, numel(style_hexagon_edges))};
        plot3(ax, [p1(1), p2(1)], [p1(2), p2(2)], [p1(3), p2(3)], ...
            'Color', st.Color, 'LineWidth', st.LineWidth, 'LineStyle', st.LineStyle);
    end
end

% --- near hrany krychle + front cut segmenty (vzdy navrch) ----------------
for k = 1:size(edge_list, 1)
    if cut_edge_mask(k)
        continue
    end
    va = vertices(edge_list(k, 1), :);
    vb = vertices(edge_list(k, 2), :);
    midpoint_near = (dot(plane_n, (va + vb) / 2) >= 0) == front_is_near;
    if ~midpoint_near
        continue
    end
    plot3(ax, [va(1), vb(1)], [va(2), vb(2)], [va(3), vb(3)], ...
        'Color', style_near.Color, 'LineWidth', style_near.LineWidth, 'LineStyle', style_near.LineStyle);
end
for i = 1:size(cut_seg_int, 1)
    if ~cut_seg_is_near(i)
        continue
    end
    p1 = cut_seg_int(i, :); p2 = cut_seg_vert(i, :);
    plot3(ax, [p1(1), p2(1)], [p1(2), p2(2)], [p1(3), p2(3)], ...
        'Color', cut_seg_color(i, :), 'LineWidth', cut_seg_width(i), 'LineStyle', cut_seg_style{i});
end

if show_hexagon_vertices
    scatter3(ax, poly3d(:, 1), poly3d(:, 2), poly3d(:, 3), style_hexagon_vertices.Size, ...
        style_hexagon_vertices.Color, 'filled', 'Marker', style_hexagon_vertices.Marker);
end

% --- hyperbolicka trajektorie (cela krivka, nebo jen tetiva mezi konci) --
if show_hyperbola_curve
    if show_hyperbola_inside_box
        if strcmp(hyperbola_display_mode, 'curve')
            plot3(ax, traj_points(:, 1), traj_points(:, 2), traj_points(:, 3), ...
                'Color', style_trajectory.Color, 'LineWidth', style_trajectory.LineWidth, ...
                'LineStyle', style_trajectory.LineStyle);
        else   % 'chord'
            plot3(ax, [traj_points(1,1), traj_points(end,1)], [traj_points(1,2), traj_points(end,2)], ...
                [traj_points(1,3), traj_points(end,3)], 'Color', style_trajectory.Color, ...
                'LineWidth', style_trajectory.LineWidth, 'LineStyle', style_trajectory.LineStyle);
        end
    end
    if show_hyperbola_outside_box
        plot3(ax, traj_before(:, 1), traj_before(:, 2), traj_before(:, 3), ...
            'Color', style_trajectory.Color, 'LineWidth', style_trajectory.LineWidth, 'LineStyle', ':');
        plot3(ax, traj_after(:, 1), traj_after(:, 2), traj_after(:, 3), ...
            'Color', style_trajectory.Color, 'LineWidth', style_trajectory.LineWidth, 'LineStyle', ':');
    end
end

h_node_in = scatter3(ax, traj_points(1,1), traj_points(1,2), traj_points(1,3), ...
    style_node_in.Size, style_node_in.Color, 'filled', 'Marker', style_node_in.Marker, ...
    'MarkerEdgeColor', style_node_in.EdgeColor, 'LineWidth', style_node_in.EdgeLineWidth);
switch node_in_zorder
    case 'top'
        uistack(h_node_in, 'top');
    case 'bottom'
        uistack(h_node_in, 'bottom');
    % 'normal' - nic, necha se v poradi jak bylo vykresleno
end

h_node_out = scatter3(ax, traj_points(end,1), traj_points(end,2), traj_points(end,3), ...
    style_node_out.Size, style_node_out.Color, 'filled', 'Marker', style_node_out.Marker, ...
    'MarkerEdgeColor', style_node_out.EdgeColor, 'LineWidth', style_node_out.EdgeLineWidth);
switch node_out_zorder
    case 'top'
        uistack(h_node_out, 'top');
    case 'bottom'
        uistack(h_node_out, 'bottom');
    % 'normal' - nic, necha se v poradi jak bylo vykresleno
end

text(ax, traj_points(1,1) + label_offset_r_in(1), traj_points(1,2) + label_offset_r_in(2), ...
    traj_points(1,3) + label_offset_r_in(3), '$(\mathbf{r}_{\mathrm{in}}, \mathbf{u}_{\mathrm{in}})$', ...
    'Interpreter', 'latex', 'FontSize', label_font_size, 'Color', 'k');
text(ax, traj_points(end,1) + label_offset_r_out(1), traj_points(end,2) + label_offset_r_out(2), ...
    traj_points(end,3) + label_offset_r_out(3), '$(\mathbf{r}_{\mathrm{out}}, \mathbf{u}_{\mathrm{out}})$', ...
    'Interpreter', 'latex', 'FontSize', label_font_size, 'Color', 'k');

% --- cary "od steny ke stene" pres oba prusecikove body -----------------
% pro kazdy ze 2 bodu (vstup/vystup z krychle) primka P + t*d oriznuta na
% box [-1,1]^3 (slab metoda) - 3x ve smeru globalnich os X/Y/Z (kazda ze 6
% ma vlastni styl), + volitelne 3x ve smeru lokalni baze roviny (e_u, e_v, h)
endpoint_pts = [traj_points(1, :); traj_points(end, :)];   % 1 = vstupni (nu_neg), 2 = vystupni (nu_pos)
axis_dirs = {[1 0 0], [0 1 0], [0 0 1]};
axis_styles_per_point = { {style_in_x,  style_in_y,  style_in_z}, ...
                          {style_out_x, style_out_y, style_out_z} };

for pt_idx = 1:2
    P = endpoint_pts(pt_idx, :);
    cross_dirs   = axis_dirs;
    cross_styles = axis_styles_per_point{pt_idx};
    if draw_basis_cross_lines
        cross_dirs   = [cross_dirs,   {e_u, e_v, plane_n}];
        cross_styles = [cross_styles, {style_basis_u, style_basis_v, style_basis_h}];
    end
    for dir_idx = 1:numel(cross_dirs)
        d = cross_dirs{dir_idx};
        t_lo = -Inf; t_hi = Inf;
        for dim = 1:3
            if abs(d(dim)) > 1e-12
                t1 = (-1 - P(dim)) / d(dim);
                t2 = ( 1 - P(dim)) / d(dim);
                t_lo = max(t_lo, min(t1, t2));
                t_hi = min(t_hi, max(t1, t2));
            end
        end
        seg = [P + t_lo * d; P + t_hi * d];
        st = cross_styles{dir_idx};
        plot3(ax, seg(:, 1), seg(:, 2), seg(:, 3), ...
            'Color', st.Color, 'LineWidth', st.LineWidth, 'LineStyle', st.LineStyle);
    end
end

if show_asymptotes
    for idx = 1:2
        seg = asym_segments{idx};
        plot3(ax, seg(:, 1), seg(:, 2), seg(:, 3), 'Color', [style_trajectory.Color, 0.9], ...
            'LineWidth', style_trajectory.LineWidth, 'LineStyle', '--');
    end
end

% --- ekvicasove body (nodes, KROME start/konec) + spojnice ---------------
if show_equal_time_points
    scatter3(ax, et_points(:, 1), et_points(:, 2), et_points(:, 3), ...
        style_equal_nodes.Size, style_equal_nodes.Color, 'filled', 'Marker', style_equal_nodes.Marker);
    plot3(ax, et_points(:, 1), et_points(:, 2), et_points(:, 3), ...
        'Color', [style_equal_nodes.Color(1:3), 0.8], 'LineWidth', 1, 'LineStyle', ':');
end

% --- tecne sipky: ekvicasove (fialove) + vstupni/vystupni, spolecne ------
% posbirej vsechny do jednoho seznamu (start bod, plny vektor, styl) a
% vykresli je jako quiver3 - styl (barva/sirka) kazde skupiny viz
% style_tangent_equal / style_tangent_in / style_tangent_out
arrow_starts = zeros(0, 3);
arrow_vecs   = zeros(0, 3);
arrow_styles = {};
if show_equal_time_points
    for i = 2:(n_equal_time_points - 1)   % 1. a posledni bod maji vlastni sipku (dole)
        d = et_tangents(i, :) * base_len * (et_speeds(i) / max_speed) * tangent_length_scale;
        arrow_starts(end+1, :) = et_points(i, :); %#ok<SAGROW>
        arrow_vecs(end+1, :)   = d;                %#ok<SAGROW>
        arrow_styles{end+1}    = style_tangent_equal; %#ok<SAGROW>
    end
end
arrow_starts(end+1, :) = traj_points(1, :);   arrow_vecs(end+1, :) = d_start; arrow_styles{end+1} = style_tangent_in;   %#ok<SAGROW>
arrow_starts(end+1, :) = traj_points(end, :); arrow_vecs(end+1, :) = d_end;   arrow_styles{end+1} = style_tangent_out;  %#ok<SAGROW>

% --- sipky "sily do centra" (~1/r^2), pridane do stejneho seznamu --------
if show_force_vectors
    max_force = max([1 ./ rs_et(:).^2; 1 ./ r_ends(:).^2]);

    if show_equal_time_points
        for i = 1:n_equal_time_points
            P0 = et_points(i, :);
            r_i = rs_et(i);
            force_len = base_len * (1 / r_i^2 / max_force) * force_scale;
            d = (-P0 / norm(P0)) * force_len;
            arrow_starts(end+1, :) = P0; %#ok<SAGROW>
            arrow_vecs(end+1, :)   = d;  %#ok<SAGROW>
            arrow_styles{end+1}    = style_force; %#ok<SAGROW>
        end
    end

    endpoint_pts_force = [traj_points(1, :); traj_points(end, :)];
    for i = 1:2
        P0 = endpoint_pts_force(i, :);
        r_i = r_ends(i);
        force_len = base_len * (1 / r_i^2 / max_force) * force_scale;
        d = (-P0 / norm(P0)) * force_len;
        arrow_starts(end+1, :) = P0; %#ok<SAGROW>
        arrow_vecs(end+1, :)   = d;  %#ok<SAGROW>
        arrow_styles{end+1}    = style_force; %#ok<SAGROW>
    end
end

for ai = 1:size(arrow_starts, 1)
    P0 = arrow_starts(ai, :);
    Dv = arrow_vecs(ai, :);
    st = arrow_styles{ai};

    if strcmp(tangent_arrow_style, 'round')
        len = norm(Dv);
        if len < 1e-12
            continue
        end
        dir_u = Dv / len;
        head_len  = tangent_arrow_head_length_frac * len;
        head_rad  = tangent_arrow_head_radius_frac * head_len;
        shaft_end = P0 + (len - head_len) * dir_u;
        tip       = P0 + Dv;

        plot3(ax, [P0(1), shaft_end(1)], [P0(2), shaft_end(2)], [P0(3), shaft_end(3)], ...
            'Color', st.Color, 'LineWidth', st.LineWidth);

        ref = [1, 0, 0];
        if abs(dir_u(1)) >= 0.9
            ref = [0, 1, 0];
        end
        u_perp = cross(dir_u, ref); u_perp = u_perp / norm(u_perp);
        v_perp = cross(dir_u, u_perp);

        cone_theta  = linspace(0, 2 * pi, tangent_arrow_n_sides + 1);
        base_circle = shaft_end + head_rad * (cos(cone_theta)' * u_perp + sin(cone_theta)' * v_perp);

        cone_vertices = [tip; base_circle];
        cone_faces = zeros(tangent_arrow_n_sides, 3);
        for s = 1:tangent_arrow_n_sides
            cone_faces(s, :) = [1, s + 1, s + 2];
        end

        patch_args = {'FaceColor', st.Color(1:3), 'EdgeColor', 'none'};
        if numel(st.Color) == 4
            patch_args = [patch_args, {'FaceAlpha', st.Color(4)}]; %#ok<AGROW>
        end
        patch(ax, 'Vertices', cone_vertices, 'Faces', cone_faces, patch_args{:});
    else   % 'quiver' - puvodni, nespolehlivy hrot
        quiver3(ax, P0(1), P0(2), P0(3), Dv(1), Dv(2), Dv(3), 0, ...
            'Color', st.Color, 'LineWidth', st.LineWidth, 'MaxHeadSize', 0.5);
    end
end

% --- ohnisko a periapsium ------------------------------------------------
if strcmp(focus_marker_style, 'sun_image')
    sun_img = imread(sun_image_path);
    sun_alpha = 1 - double(min(sun_img, [], 3)) / 255;   % bile pozadi -> pruhledne

    % billboard - ctverec kolmy na smer ke kamere (view_dir), aby "slunce"
    % vzdy smerovalo celem k divakovi bez ohledu na natoceni pohledu
    sun_ref = [1, 0, 0];
    if abs(view_dir(1)) >= 0.9
        sun_ref = [0, 1, 0];
    end
    sun_u = cross(view_dir, sun_ref); sun_u = sun_u / norm(sun_u);
    sun_v = cross(view_dir, sun_u);

    half = sun_image_size / 2;
    c00 = -half * sun_u - half * sun_v;
    c10 =  half * sun_u - half * sun_v;
    c01 = -half * sun_u + half * sun_v;
    c11 =  half * sun_u + half * sun_v;
    sun_X = [c00(1), c10(1); c01(1), c11(1)];
    sun_Y = [c00(2), c10(2); c01(2), c11(2)];
    sun_Z = [c00(3), c10(3); c01(3), c11(3)];

    surface(ax, sun_X, sun_Y, sun_Z, 'CData', sun_img, 'FaceColor', 'texturemap', ...
        'EdgeColor', 'none', 'FaceAlpha', 'texturemap', 'AlphaData', sun_alpha, ...
        'AlphaDataMapping', 'none');
else
    scatter3(ax, 0, 0, 0, 40, 'black', 'filled');
end

if show_periapsis
    p_point = periapsis * e_u;
    scatter3(ax, p_point(1), p_point(2), p_point(3), 30, 'red', 'filled');
    text(ax, p_point(1) + label_offset_p(1), p_point(2) + label_offset_p(2), p_point(3) + label_offset_p(3), ...
        '$\mathbf{p}$', 'Interpreter', 'latex', 'FontSize', label_font_size, 'Color', 'r');
end

% --- baze roviny trajektorie (periapsium / normala / 3. kolmy vektor) ----
if show_orbital_basis
    basis_vecs    = [e_u; plane_n; e_v];
    basis_colors  = [color_darkorange; color_purple; color_teal];
    basis_labels  = {'$\hat{\mathbf{p}}$', '$\hat{\mathbf{h}}$', '$\hat{\mathbf{b}}$'};
    basis_offsets = {label_offset_basis_u, label_offset_basis_h, label_offset_basis_v};
    for i = 1:3
        d = basis_vecs(i, :) * basis_length;
        bcol = basis_colors(i, :);

        if strcmp(basis_arrow_style, 'round')
            len = norm(d);
            dir_u = d / len;
            head_len  = basis_arrow_head_length_frac * len;
            head_rad  = basis_arrow_head_radius_frac * head_len;
            shaft_end = (len - head_len) * dir_u;
            tip       = d;

            plot3(ax, [0, shaft_end(1)], [0, shaft_end(2)], [0, shaft_end(3)], ...
                'Color', bcol, 'LineWidth', 2);

            ref = [1, 0, 0];
            if abs(dir_u(1)) >= 0.9
                ref = [0, 1, 0];
            end
            u_perp = cross(dir_u, ref); u_perp = u_perp / norm(u_perp);
            v_perp = cross(dir_u, u_perp);

            cone_theta  = linspace(0, 2 * pi, basis_arrow_n_sides + 1);
            base_circle = shaft_end + head_rad * (cos(cone_theta)' * u_perp + sin(cone_theta)' * v_perp);

            cone_vertices = [tip; base_circle];
            cone_faces = zeros(basis_arrow_n_sides, 3);
            for s = 1:basis_arrow_n_sides
                cone_faces(s, :) = [1, s + 1, s + 2];
            end
            patch(ax, 'Vertices', cone_vertices, 'Faces', cone_faces, ...
                'FaceColor', bcol, 'EdgeColor', 'none');
        else   % 'quiver' - puvodni, nespolehlivy hrot
            quiver3(ax, 0, 0, 0, d(1), d(2), d(3), 0, 'Color', bcol, ...
                'LineWidth', 2, 'MaxHeadSize', 0.5);
        end

        o = basis_offsets{i};
        text(ax, d(1) + o(1), d(2) + o(2), d(3) + o(3), basis_labels{i}, ...
            'Interpreter', 'latex', 'FontSize', label_font_size, 'Color', bcol);
    end
end

%% --- Legenda (jen krychle - presne jako v predloze, viz pozn. nize) -----
% V puvodnim Pythonu vola ax.legend(handles=...) jen plot_cube_cross_section,
% PRED nakreslenim hyperboly - popisky pridane pres label= u hyperboly se do
% legendy nikdy nedostanou (legend() se podruhe nevola). Legenda tedy
% odpovida jen krychli, presne jako ve vyslednem obrazku z Pythonu.
h1 = plot3(ax, nan, nan, nan, 'Color', style_near.Color, 'LineWidth', style_near.LineWidth, 'LineStyle', style_near.LineStyle);
h2 = plot3(ax, nan, nan, nan, 'Color', style_far.Color, 'LineWidth', style_far.LineWidth, 'LineStyle', style_far.LineStyle);
h3 = plot3(ax, nan, nan, nan, 'Color', style_border1.Color, 'LineWidth', style_border1.LineWidth, 'LineStyle', style_border1.LineStyle);
h4 = plot3(ax, nan, nan, nan, 'Color', style_border2.Color, 'LineWidth', style_border2.LineWidth, 'LineStyle', style_border2.LineStyle);
h5 = plot3(ax, nan, nan, nan, 'Color', 'red', 'Marker', 'o', 'LineStyle', 'none');

legend_handles = [h1, h2, h3, h4, h5];
legend_labels = {'Near', 'Far', 'Border 1', 'Border 2', 'prusecik'};

if ~strcmp(plane_shape, 'none')
    h6 = fill(ax, nan, nan, cmap_blues_r(round(end/2), :), 'FaceAlpha', 0.9, 'EdgeColor', 'none');
    legend_handles = [legend_handles, h6];
    legend_labels = [legend_labels, {'rovina (gradient podle z)'}];
end
if strcmp(plane_shape, 'hexagon')
    h7 = plot3(ax, nan, nan, nan, 'Color', plane_border_color, 'LineWidth', plane_border_linewidth);
    legend_handles = [legend_handles, h7];
    legend_labels = [legend_labels, {'hranice sestiuhelniku'}];
end
% if false
%    legend(ax, legend_handles, legend_labels, ...
%   'Location', 'northwest', 'FontSize', 8, 'Color', 'white', 'EdgeColor', 'black');

%% --- Vypisy + ulozeni (stejne jako posledni bunka trajectories.ipynb) ---
fprintf('cas pruletu mezi pruseciky: %.6f\n', flight_dt);
disp('rychlosti v ekvicasovych bodech:');
disp(et_speeds);

out_dir = fileparts(mfilename('fullpath'));
exportgraphics(fig, fullfile(out_dir, 'cube_and_hyperbola_matlab.png'), 'Resolution', 110);
exportgraphics(fig, fullfile(out_dir, 'cube_and_hyperbola_matlab.pdf'), 'Resolution', 600);
