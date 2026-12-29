clear; clc; 

% Authors: Patrick O'Rourke & Orihah Marshall
% This allowed us to not run the code everytime for plotting - set to true to run through all code 

Load_new = true;

if Load_new == true

    grids = [51 11; 101 21; 201 41; 401 81];
    contours_t025_T2 = cell(size(grids, 1), 1);
    runtimes_T2 = cell(size(grids, 1), 1);
    centreline_t025_T2 = cell(size(grids, 1), 1);
    
    for k = 1:size(grids, 1)
    
        nx = grids(k, 1);
        ny = grids(k, 2);
    
        [~,~,contour_t025,runtime_T2, ~] = SoluteModel(nx, ny, 0.005, 1, 1);
    
        contours_t025_T2{k} = contour_t025;
        runtimes_T2{k} = runtime_T2;
        centreline_t025_T2{k} = contour_t025(:,(ny+1)/2);
    
    end
    
save('T2_Results.mat', 'grids', 'contours_t025_T2', 'runtimes_T2', 'centreline_t025_T2')
end

%-------------------------- T2 PLotting ----------------------------%

load("T2_Results.mat")

% Plotting t* = 0.25 contour Plots
FONTSIZE = 17;
NUMBER_SIZE = 12;

figure('Units','centimeters','Position',[2 2 22 10])

cmax = max(contours_t025_T2{4}(:)) + 0.01;  % 0.01 is a small value to ensure all concentration are captured in each contour
cmin = 0;
title_array = ["(a) 50x10", "(b) 100x20","(c) 200x40", "(d) 400x80"];

for k = 1:size(grids, 1)
    subplot(2, 2, k)
    x_star = linspace(0, 5, grids(k, 1));
    y_star = linspace(-0.5, 0.5, grids(k, 2));
    contourf(x_star, y_star, contours_t025_T2{k}')
    clim([cmin cmax]);
    xlabel("x*", 'FontSize', FONTSIZE)
    ylabel("y*", 'FontSize',FONTSIZE, Rotation=0)
    ax = gca;
    ax.FontSize = NUMBER_SIZE;
    xticks(0:1:5)
    yticks(-0.5:0.25:0.5)
    title(title_array(k), 'FontSize', FONTSIZE-2)
    colorbar
end
exportgraphics(gcf,'T2_ContourComparison.pdf', 'ContentType','vector');

% centreline Figure

figure('Units','centimeters','Position',[2 2 22 10])
hold on

for k = 1:size(grids, 1)
    x = linspace(0,5,length(centreline_t025_T2{k}));
    plot(x,centreline_t025_T2{k}, 'LineWidth',1.5)
end
xlabel('x^*', 'FontSize', FONTSIZE+1)
ylabel('C^*', 'FontSize',FONTSIZE+1, 'Rotation',0)
ax = gca;
ax.FontSize = NUMBER_SIZE+3;
legend('50x10', '100x20', '200x40', '400x80', 'Location','best', 'Fontsize', FONTSIZE-1)
grid on 
exportgraphics(gcf,'T2_CentrelineComparison.pdf', 'ContentType','vector');

% Calculating Relative differences between grids (reduce the grid to match the course grid)
E1 = sum(abs(centreline_t025_T2{2}(1:2:end) - centreline_t025_T2{1}))/sum(abs(centreline_t025_T2{2}(1:2:end)))*100;
E2 = sum(abs(centreline_t025_T2{3}(1:2:end) - centreline_t025_T2{2}))/sum(abs(centreline_t025_T2{3}(1:2:end)))*100;
E3 = sum(abs(centreline_t025_T2{4}(1:2:end) - centreline_t025_T2{3}))/sum(abs(centreline_t025_T2{4}(1:2:end)))*100;
    
figure('Units','centimeters','Position',[2 2 22 8])

% Plotting T2 grid spacing

h_spacing = [5/50, 5/100, 5/200, 5/400];
E = [E1,E2,E3];

subplot(1, 2, 1)
plot(h_spacing(2:end),E, 'o-','LineWidth', 1.5)
xlim([0 h_spacing(2)])
xlabel('Grid Spacing, h^*')
ylabel('Relative difference (%)')
ax = gca;
ax.FontSize = NUMBER_SIZE+1;
grid on

% Plotting T2 Computational time

runtime_values = cell2mat(runtimes_T2);
subplot(1, 2, 2)
plot(h_spacing, runtime_values, 'o-','LineWidth', 1.5)
xlim([0 h_spacing(1)])
xlabel('Grid Spacing, h^*')
ylabel('Computational Time (s)')
ax = gca;
ax.FontSize = NUMBER_SIZE+1;
grid on

exportgraphics(gcf,'T2_RelativeDiff_and_ComputationTime.pdf', 'ContentType','vector');


% ----------------------------- T3 --------------------------------------%

Chosen_nx = 201;
Chosen_ny = 41;


if Load_new == true

    dt_values = [0.005, 0.0025, 0.00125, 0.000625];
    
    contours_t025_T3 = cell(length(dt_values), 1);
    runtimes_T3 = cell(length(dt_values), 1);
    centreline_t025_T3 = cell(length(dt_values), 1);
    
    for k = 1:length(dt_values)
    
        Delta_tau = dt_values(k);
    
        [~,~,contour_t025_T3,runtime_T3, ~] = SoluteModel(Chosen_nx, Chosen_ny, Delta_tau, 1, 1);
    
        contours_t025_T3{k} = contour_t025_T3;
        runtimes_T3{k} = runtime_T3;
        centreline_t025_T3{k} = contour_t025_T3(:,(Chosen_ny+1)/2);
    end
    
save('T3_Results.mat', 'dt_values', 'contours_t025_T3', 'runtimes_T3', 'centreline_t025_T3')
end

load('T3_Results.mat')

%-------------------------- T3 PLotting ----------------------------%

% T3 Plotting t* = 0.25 contour Plots

figure('Units','centimeters','Position',[2 2 22 10])

cmax = max(contours_t025_T3{4}(:)) + 0.01;  % 0.01 is a small value to ensure all concentration are captured in each contour
cmin = 0;
title_array = ["(a) \Deltat^* = 0.005", "(b) \Deltat^* = 0.0025","(c) \Deltat^* = 0.00125", "(d) \Deltat^* = 0.000625"];

for k = 1:length(dt_values)
    subplot(2, 2, k)
    x_star = linspace(0, 5, Chosen_nx);
    y_star = linspace(-0.5, 0.5, Chosen_ny);
    contourf(x_star, y_star, contours_t025_T3{k}')
    clim([cmin cmax]);
    xlabel("x*", 'FontSize', FONTSIZE)
    ylabel("y*", 'FontSize',FONTSIZE, Rotation=0)
    ax = gca;
    ax.FontSize = NUMBER_SIZE;
    xticks(0:1:5)
    yticks(-0.5:0.25:0.5)
    title(title_array(k), 'FontSize', FONTSIZE-2)
    colorbar
end
exportgraphics(gcf,'T3_ContourComparison.pdf', 'ContentType','vector');

% T3 centreline Figure

figure('Units','centimeters','Position',[2 2 22 10])
hold on

for k = 1:length(dt_values)
    x = linspace(0,5,length(centreline_t025_T3{k}));
    plot(x,centreline_t025_T3{k}, 'LineWidth',1.5)
end
xlabel('x^*', 'FontSize', FONTSIZE+1)
ylabel('C^*', 'FontSize',FONTSIZE+1, 'Rotation',0)
ax = gca;
ax.FontSize = NUMBER_SIZE+3;
legend('\Deltat^* = 0.005','\Deltat^* = 0.0025','\Deltat^* = 0.00125','\Deltat^* = 0.000625', 'Location','best', 'Fontsize', FONTSIZE-1)
grid on 
exportgraphics(gcf,'T3_CentrelineComparison.pdf', 'ContentType','vector');

% reduce the grid to match the course

size(centreline_t025_T3{1})
size(centreline_t025_T3{4}(1:8:end))
E_time_1 = sum(abs(centreline_t025_T3{1} - centreline_t025_T3{4}))/sum(abs(centreline_t025_T3{4}))*100;
E_time_2 = sum(abs(centreline_t025_T3{2} - centreline_t025_T3{4}))/sum(abs(centreline_t025_T3{4}))*100;
E_time_3 = sum(abs(centreline_t025_T3{3} - centreline_t025_T3{4}))/sum(abs(centreline_t025_T3{4}))*100;

E_times = [E_time_1,E_time_2,E_time_3];

figure('Units','centimeters','Position',[2 2 22 8])

% Plotting T3 E_time agasint dt*

subplot(1, 2, 1)
plot(dt_values(1:end-1),E_times, 'o-','LineWidth', 1.5)
xlim([0 dt_values(1)])
xlabel('\Deltat^*')
ylabel('E_{time} (%)')
ax = gca;
ax.FontSize = NUMBER_SIZE+1;
grid on

% Plotting T3 Computational time

runtime_values = cell2mat(runtimes_T3);
subplot(1, 2, 2)
plot(dt_values, runtime_values, 'o-','LineWidth', 1.5)
xlim([0 dt_values(1)])
xlabel('\Deltat^*')
ylabel('Computational Time (s)')
ax = gca;
ax.FontSize = NUMBER_SIZE+1;
grid on

exportgraphics(gcf,'T3_Etimediff_and_ComputationTime.pdf', 'ContentType','vector');

% ------------------------------------ T4  ----------------------------- %
Chosen_delta_tau = 0.0025;

if Load_new == true

    Pe_values = [1 5 10];
    
    final_contours_T4 = cell(length(Pe_values), 1);
    contours_t025_T4 = cell(length(Pe_values), 1);
    contours_t050_T4 = cell(length(Pe_values), 1);
    centrelines_t025_T4 = cell(length(Pe_values), 1);
    centrelines_t050_T4 = cell(length(Pe_values), 1);
    centrelines_t100_T4 = cell(length(Pe_values), 1);
    
    for k = 1:length(Pe_values)
    
        Pe = Pe_values(k);
    
        [contour_final_T4, contour_t050_T4, contour_t025_T4, ~, ~] = SoluteModel(Chosen_nx, Chosen_ny, Chosen_delta_tau, 1, Pe);
    
        final_contours_T4{k} = contour_final_T4;
        contours_t025_T4{k} = contour_t025_T4;
        contours_t050_T4{k} = contour_t050_T4;
        centrelines_t025_T4{k} = contour_t025_T4(:, (Chosen_ny+1)/2);
        centrelines_t050_T4{k} = contour_t050_T4(:, (Chosen_ny+1)/2);
        centrelines_t100_T4{k} = contour_final_T4(:, (Chosen_ny+1)/2);

    end
    save('T4_Results.mat', 'Pe_values', 'final_contours_T4', ...
        'contours_t025_T4','contours_t050_T4', 'centrelines_t025_T4', ...
        'centrelines_t050_T4', 'centrelines_t100_T4')
end

load('T4_Results.mat')
% -------------------------------T4 Plotting --------------------------%
% T4 Plotting contour plots at t* = 0.25, 0.5 and 1.0 for Pe = 1, 5, 10 

figure('Units','centimeters','Position',[2 2 24 18])

title_array = ["Pe = 1, y*", "Pe = 5, y*","Pe = 10, y*"];
x_star = linspace(0, 5, Chosen_nx);
y_star = linspace(-0.5, 0.5, Chosen_ny);
cmax = max(contours_t025_T4{3}(:)) + 0.01;  % 0.01 is a small value to ensure all concentration are captured in each contour
cmin = 0;

for k = 1:length(Pe_values)
    subplot(3, 3, (k-1)*3+1)
    contourf(x_star, y_star, contours_t025_T4{k}')
    clim([cmin cmax])
    xlabel("x*", 'FontSize', FONTSIZE)
    ylabel(title_array(k), 'FontSize',FONTSIZE, 'Rotation',0)
    ax = gca;
    ax.FontSize = NUMBER_SIZE-1;
    xticks(0:1:5)
    yticks(-0.5:0.25:0.5)
    if k == 1
        title('t* = 0.25', 'FontSize', FONTSIZE-2)
    end


    subplot(3, 3, (k-1)*3+2)
    contourf(x_star, y_star, contours_t050_T4{k}')
    clim([cmin cmax])
    xlabel("x*", 'FontSize', FONTSIZE)
    ax = gca;
    ax.FontSize = NUMBER_SIZE-1;
    xticks(0:1:5)
    yticks(-0.5:0.25:0.5)
    if k == 1
        title('t* = 0.50', 'FontSize', FONTSIZE-2)
    end

    subplot(3, 3, (k-1)*3+3)
    contourf(x_star, y_star, final_contours_T4{k}')
    clim([cmin cmax])
    xlabel("x*", 'FontSize', FONTSIZE)
    ax = gca;
    ax.FontSize = NUMBER_SIZE-1;
    xticks(0:1:5)
    yticks(-0.5:0.25:0.5)
    if k == 1
        title('t* = 1.00', 'FontSize', FONTSIZE-2)
    end
end

cb = colorbar;
cb.Position = [0.92 0.11 0.02 0.815];
cb.FontSize = FONTSIZE-3;
cb.Label.String = 'C^*';
exportgraphics(gcf,'T4_ContourComparison.pdf', 'ContentType','vector');

% T4 centreline Figures

figure('Units','centimeters','Position',[2 2 22 10])
hold on

for k = 1:length(Pe_values)
    x = linspace(0,5,Chosen_nx);
    plot(x,centrelines_t025_T4{k}, 'LineWidth',1.5)
end
xlabel('x^*', 'FontSize', FONTSIZE+1)
ylabel('C^*', 'FontSize',FONTSIZE+1, 'Rotation',0)
ax = gca;
ax.FontSize = NUMBER_SIZE+3;
legend('Pe = 1','Pe = 5','Pe = 10','Location','best', 'Fontsize', FONTSIZE-2)
title("t^* = 0.25", 'FontSize',FONTSIZE-2)
grid on 
exportgraphics(gcf,'T4_CentrelineComparison_t025.pdf', 'ContentType','vector');

figure('Units','centimeters','Position',[2 2 22 10])
hold on

for k = 1:length(Pe_values)
    x = linspace(0,5,Chosen_nx);
    plot(x,centrelines_t050_T4{k}, 'LineWidth',1.5)
end
xlabel('x^*', 'FontSize', FONTSIZE+1)
ylabel('C^*', 'FontSize',FONTSIZE+1, 'Rotation',0)
ax = gca;
ax.FontSize = NUMBER_SIZE+3;
legend('Pe = 1','Pe = 5','Pe = 10','Location','best', 'Fontsize', FONTSIZE-2)
title("t^* = 0.50", 'FontSize',FONTSIZE-2)
grid on 
exportgraphics(gcf,'T4_CentrelineComparison_t050.pdf', 'ContentType','vector');

figure('Units','centimeters','Position',[2 2 22 10])
hold on

for k = 1:length(Pe_values)
    x = linspace(0,5,Chosen_nx);
    plot(x,centrelines_t100_T4{k}, 'LineWidth',1.5)
end
xlabel('x^*', 'FontSize', FONTSIZE+1)
ylabel('C^*', 'FontSize',FONTSIZE+1, 'Rotation',0)
ax = gca;
ax.FontSize = NUMBER_SIZE+3;
legend('Pe = 1','Pe = 5','Pe = 10','Location','best', 'Fontsize', FONTSIZE-2)
title("t^* = 1.00", 'FontSize',FONTSIZE-2)
grid on 
exportgraphics(gcf,'T4_CentrelineComparison_t100.pdf', 'ContentType','vector');

% Evaluating the Mass 

% Defining the initial solute cloud
initial_solute_radius = 0.2; % Radius of cloud
initial_solute_position = [0.9, 0.0]; % Initial non dimensional position of cloud

% Intialising concentration matrix
initial_concentration_matrix = zeros(Chosen_nx,Chosen_ny);

x_Length = 5;
y_Length = 1;
dx = x_Length/(Chosen_nx-1); % uniform grid spacing in x* 
dy = y_Length/(Chosen_ny-1); % unifrom grid spacing in y* 

for i = 1:Chosen_nx
    for j = 1:Chosen_ny
        x_position = (i-1)*dx; % position along x* of grid number i,j
        y_position = -0.5 + (j-1)*dy; % posiiton along y* of grid number i,j

        % Calculating the radius of grid point i,j from initial position
        r_star = sqrt((x_position-initial_solute_position(1))^2 + (y_position-initial_solute_position(2))^2 );

        % Only store its value if less than Radius of cloud defined
        if r_star <= initial_solute_radius
            initial_concentration_matrix(i,j) = 0.5*(1+cos(pi*r_star/initial_solute_radius));
        end
    end
end

% Creating grid of weights for sum
wx = ones(Chosen_nx, 1);
wy = ones(1,Chosen_ny);
wx([1 end]) = 0.5;
wy([1 end]) = 0.5;
W = wx*wy;

M_initial = dx*dy*sum(sum(initial_concentration_matrix.*W));
M_check_t025 = zeros(length(Pe_values), 1);
M_check_t050 = zeros(length(Pe_values), 1);
M_check_t100 = zeros(length(Pe_values), 1);

for k = 1:length(Pe_values)
    M_check_t025(k) = dx*dy*sum(sum(contours_t025_T4{k}.*W))/M_initial;
    M_check_t050(k) = dx*dy*sum(sum(contours_t050_T4{k}.*W))/M_initial;
    M_check_t100(k) = dx*dy*sum(sum(final_contours_T4{k}.*W))/M_initial;
end

time = [0.25 0.5 1.0];
M = [M_check_t025 M_check_t050 M_check_t100];

figure('Units','centimeters','Position',[2 2 22 8])
hold on 

for k = 1:length(Pe_values)
    plot(time, M(k, :), 'LineWidth',1.5)
end

xlabel('t^*', 'FontSize', FONTSIZE+1)
ylabel('M^*/ M_{initial}', 'FontSize',FONTSIZE+1, 'Rotation',0)
ax = gca;
ax.FontSize = NUMBER_SIZE+2;
legend('Pe = 1', 'Pe = 5', 'Pe = 10', 'Location','best', 'Fontsize', FONTSIZE-1)
grid on 
exportgraphics(gcf,'T4_MassCheck.pdf', 'ContentType','vector');

% ------------------------------- T1 -----------------------------------%

function [contour_t_100, contour_t_050, contour_t_025, runtime, centreline] = SoluteModel(nx, ny, Delta_tau, tau_end, Pe)
    
    % nx = number of grid point along x-direction
    % ny = number of grid points along y-direction
    % Delta_tau = time step
    % tau_end = final time evaluated
    % Pe = Peclet Number

    % Starting the clock for timer
    tic
    
    x_Length = 5; %  non dimensional x* Length
    y_length = 1; % non dimensional y* Length
    
    dx = x_Length/(nx-1); % uniform grid spacing in x* 
    dy = y_length/(ny-1); % unifrom grid spacing in y* 
    
    % Time (dimensionless) parameters
    tau = 0; % iniital time
    
    % Defining the initial solute cloud
    initial_solute_radius = 0.2; % Radius of cloud
    initial_solute_position = [0.9, 0.0]; % Initial non dimensional position of cloud
  
    % Intialising concentration matrix
    initial_concentration_matrix = zeros(nx,ny);
    
   for i = 1:nx
        for j = 1:ny
            x_position = (i-1)*dx; % position along x* of grid number i,j
            y_position = -0.5 + (j-1)*dy; % posiiton along y* of grid number i,j
    
            % Calculating the radius of grid point i,j from initial position
            r_star = sqrt((x_position-initial_solute_position(1))^2 + (y_position-initial_solute_position(2))^2 );
    
            % Only store its value if less than Radius of cloud defined
            if r_star <= initial_solute_radius
                initial_concentration_matrix(i,j) = 0.5*(1+cos(pi*r_star/initial_solute_radius));
            end
        end
    end
    
    % Collapse to vector which which traverses across rwos in increasing columns 
    c_star_initial = initial_concentration_matrix(:);
    
    % check that dx equals dy (should be true for all cases in coursework)
    if dx ~= dy
        error('dx and dy must be equal')
    end
    
    % grid spacing with dx = dy 
    h_star = dx;
    
    % Inital condition at t=0 
    c_star_old = c_star_initial;

    % Defining relaxation factor for Gauss-ziedal
    relaxation_factor = 1;
    
    % Initialising contours (incase of error to prevent simulation stopping)
    contour_t_025 = [];
    contour_t_050 = [];
    
    while tau < tau_end
    
        error = 1;
        c_star_previous_time = c_star_old; % concentration array holding previous time step
        
        c_new = c_star_old; % Initial Guess for concentration solution after timestep
        
        while error > 10^-6
        
            c_prev = c_new; % previous concentration iteration values
        
            for i = 1:nx
                for j = 1:ny
        
                    c = (j-1)*nx + i; % grid number of current iteration
        
                    y_position = -0.5 + (j-1)*dy; % posiiton along y* of grid number i,j 
                    u_star = (3/2)*Pe*(1 - 4*y_position^2); % u* each grid number i,j 
        
                    A = 1 + 4*Delta_tau/h_star^2; % (coefficient on C*[i,j])
                    B = (u_star/(2*h_star) - 1/h_star^2)*Delta_tau; % (coefficient on C*[i+1,j])
                    C = (-u_star/(2*h_star) - 1/h_star^2)*Delta_tau; % (coefficient on C*[i-1,j])
                    D = -Delta_tau/h_star^2; % (coefficient on C*[i,j+1] & C*[i,j-1])
        

                    % Previous and new values are selected based on if the gauss zidel has traversed to that point in the grid
                    % i.e. any points in the positive i or j use the previous solution


                    % Interior Node equations
                    if i > 1 && i < nx && j > 1 && j < ny
        
                        c_GS = (c_star_previous_time(c) - B*c_prev(c+1) - C*c_new(c-1) - D*c_prev(c+nx) - D*c_new(c-nx) ) / A;
        
                    % Top wall equations
                    elseif i > 1 && i < nx && j == ny
        
                        c_GS = (c_star_previous_time(c) - B*c_prev(c+1) - C*c_new(c-1) - D*c_new(c-nx) ) / (A + D);
        
                    % Bottom wall equations
                    elseif i > 1 && i < nx && j == 1
        
                        c_GS = (c_star_previous_time(c) - B*c_prev(c+1)- C*c_new(c-1) - D*c_prev(c+nx) ) / (A + D);
        
                    % Outlet equations
                    elseif i == nx && j > 1 && j < ny
        
                        c_GS = (c_star_previous_time(c) - C*c_new(c-1) - D*c_prev(c+nx) - D*c_new(c-nx) ) / (A + B);
        
                    % Top-right corner equation
                    elseif i == nx && j == ny
        
                        c_GS = (c_star_previous_time(c) - C*c_new(c-1) - D*c_new(c-nx) ) / (A + B + D);
        
                    % Bottom-right corner
                    elseif i == nx && j == 1
        
                        c_GS = (c_star_previous_time(c) - C*c_new(c-1) - D*c_prev(c+nx) ) / (A + B + D);
        
                    % Inlet (always just 0)
                    else
                        c_GS = 0;
        
                    end
                    
                    % Updating grid point c in concentation array from previous iteration using relaxed gauss ziedel

                    c_new(c) = relaxation_factor*c_GS + (1-relaxation_factor)*c_prev(c);
        
                end
            end

            % currently a new concentration matrix (c_new) has applied an iteration of gauss ziedel

            error = max(abs(c_new-c_prev)) / max(max(abs(c_new)),1e-12); % Check if solution has converged
        
        end

        % Solution converged, set new timestep (next timesteps previous) 
        c_star_old = c_new;

        % Plot contours at tau = 0.25 & 0.5
        if abs((tau+Delta_tau)-0.25) < 1e-5
            contour_t_025 = reshape(c_new,nx,ny);
        end
        
        if abs((tau+Delta_tau)-0.5) < 1e-5
            contour_t_050 = reshape(c_new,nx,ny);
        end

        % Increase timestep

        tau = tau + Delta_tau;
    end

    % Provides solution runtime
    runtime = toc;
    
    contour_t_100 = reshape(c_new,nx,ny);

    centreline = contour_t_100(:,(ny+1)/2);
end