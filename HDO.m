function  [Best_fitness,Best_position,Convergence_curve ,Poppolation_history] = HDO(Popsize,Maxiteration,LB,UB,Dim,Fobj)
memory_pop=[];
memory_fitness=[];
dandelions=initialize(Popsize,Dim,UB,LB);
dandelionsFitness = zeros(Popsize, 1);
Convergence_curve=zeros(1,Maxiteration);

for i=1:Popsize
    dandelionsFitness(i)=Fobj(dandelions(i,:));
end

% 应用记忆机制（首次迭代）
[dandelions, dandelionsFitness, memory_pop, memory_fitness] =Memory(dandelions, dandelionsFitness, memory_pop, memory_fitness);

% Calculate the fitness values of initial dandelions.
[~,sorted_indexes]=sort(dandelionsFitness);
Best_position=dandelions(sorted_indexes(1),:);  %B_p为1行Dim列数组
Best_fitness = dandelionsFitness(sorted_indexes(1));
Convergence_curve(1)=Best_fitness;

Poppolation_history = cell(Maxiteration, 1);
Poppolation_history{1} = dandelions;
t=2;
while t<=Maxiteration+1
    %参数生成
    R=randn(Popsize,Dim);
    alpha=rand()*((1/Maxiteration^2)*t^2-2/Maxiteration*t+1); % eq.(8) in this paper        %6 in note
    Elite = repmat(Best_position, Popsize, 1);
    Step_length = levy(Popsize,Dim,1.5);
    
    % 预计算边界值
    bound1 = ceil(Maxiteration/4);
    bound2 = ceil(Maxiteration/2);
 %% 第一阶段
    if t <= bound1
         for i=1:Popsize
            lamb=abs(randn(1,Dim));
            theta=(2*rand()-1)*pi;
            row=1/exp(theta);
            vx=row*cos(theta);
            vy=row*sin(theta);
            beta = vx.*vy.*lognpdf(lamb,0,1);
            r=randi([1,Popsize]);
            dandelions(i,:)=dandelions(i,:)+alpha.*beta.*(dandelions(r,:)-dandelions(i,:));
         end
        %第二阶段
    elseif (bound1 < t) && (t <= bound2)
        lamb=abs(randn(1,Dim));
        theta=(2*rand()-1)*pi;
        row=1/exp(theta);
        vx=row*cos(theta);
        vy=row*sin(theta);
        beta = vx.*vy.*lognpdf(lamb,0,1);
        for i = 1:Popsize
            if i<Popsize/2+1
                dandelions(i,:)=Elite(i,:)+alpha*beta.*Step_length(i,:).*(Step_length(i,:).*Elite(i,:)-dandelions(i,:));       
            else
                dandelions(i,:)=dandelions(i,:)+alpha*beta.*R(i,:).*(R(i,:).*Elite(1,:)-dandelions(i,:));  
            end
        end
    % 第三阶段
    else
        for i = 1:Popsize
            lamb=abs(randn(1,Dim));
            theta=(2*rand()-1)*pi;
            row=1/exp(theta);
            vx=row*cos(theta);
            vy=row*sin(theta);
            beta = vx.*vy.*lognpdf(lamb,0,1);
            dandelions(i,:) = Elite(i,:) + alpha*beta.*Step_length(i,:).*(Step_length(i,:).*Elite(i,:)-dandelions(i,:));
        end
    end
    dandelions = max(min(dandelions, UB), LB); 
    
    % 计算当前适应度
    for i = 1:Popsize
        dandelionsFitness(i) = Fobj(dandelions(i, :));
    end
    
    % === 关键修改：在精英选择前应用海洋记忆 ===
%     [dandelions, dandelionsFitness, memory_pop, memory_fitness] = Memory(dandelions, dandelionsFitness, memory_pop, memory_fitness);
    [Best_fitness,Best_position] = Elite_Cal(Fobj, dandelions, Popsize, Best_fitness, Best_position);
    
%% 进行解增强
    for i=1:Popsize  %遍历每个个体，随机对个体进行解增强
        EXP=exp(-5*rand*t/Maxiteration);
        r = randi([-1, 1]);  % r 为1或-1、0
        u=2*rand(1,Dim); 
        w=Unifrnd(0,2,1,Dim).*EXP;                

        [A,B,C]=RndX(Popsize,i);
        Xavg=(dandelions(A,:)+dandelions(B,:)+dandelions(C,:))/3;           

        gamma=rand(1,Dim); 
        dandelions_n1= gamma.*(Best_position)+(1-gamma).*(Xavg);
        dandelions_n2 = zeros(1, Dim);  % 预分配
        for j=1:Dim %让n2每一位 每个Dim都随机计算
            if w(j) >1 %% 10%概率
                dandelions_n2(j) = dandelions_n1(j)+r*w(j)*abs((dandelions_n1(j)-Xavg(j))+randn);
            else
                dandelions_n2(j) = (dandelions_n1(j)-Xavg(j))+r*w(j)*abs((u(j).*dandelions_n1(j)-Xavg(j))+randn);
            end
            % 边界检查移到循环外
        end
        dandelions_n2 = max(min(dandelions_n2, UB), LB);  % 边界修正

        %计算new2是否为更强解，如果是则顶替第 i 个解
        n2_fitness = Fobj(dandelions_n2);
        dandelions_i_fitness = Fobj(dandelions(i,:));
        if n2_fitness < dandelions_i_fitness
            dandelions(i,:) = dandelions_n2;
        else
            gama = rand.*(dandelions(i,:)-rand(1,Dim).*(UB-LB)).*exp(-4*t/Maxiteration);  
            Stp=rand(1,Dim).*((Best_position-rand(1,Dim).*Xavg)+gama);
            DelX = 2*rand(1,Dim).*(abs(Stp));   

            C_val=randi([1 2])*(1-rand);
            r1=rand(1,Dim);
            r2=rand(1,Dim);
            Fit = [Fobj(dandelions(A,:)), Fobj(dandelions(B,:)), Fobj(dandelions(C,:))];
            Best = max(Fit);
            Worst = min(Fit);

            K1 = 0.5*(rand(1,Dim).*Best-C_val.*Worst);
            K2 = 0.5*(rand(1,Dim).*(Worst+r2.*K1.*DelX/2)-(C_val*Best+r1.*K1.*DelX/2));
            K3 = 0.5*(rand(1,Dim).*(Worst+r2.*K2.*DelX/2)-(C_val*Best+r1.*K2.*DelX/2));
            K4 = 0.5*(rand(1,Dim).*(Worst+r2.*K3.*DelX)-(C_val*Best+r1.*K3.*DelX));

            XRK = (K1+2.*K2+2.*K3+K4)/6;  % RK方法标准权重

            dandelions_n3 = (dandelions_n2-rand(1,Dim).*dandelions_n2)+ alpha*(rand(1,Dim).*XRK+(2*rand(1,Dim).*Best_position-dandelions_n2));  
            dandelions_n3 = max(min(dandelions_n3, UB), LB);  % 边界修正
            n3_fitness=Fobj(dandelions_n3);
            if n3_fitness < dandelions_i_fitness
                dandelions(i,:) = dandelions_n3;
            end
        end 
    end
    [dandelions, dandelionsFitness, memory_pop, memory_fitness] = Memory(dandelions, dandelionsFitness, memory_pop, memory_fitness);
    %% RAPM随机空气动力扰动
    Door = 0.2;
        if rand()<Door
            U=rand(Popsize, Dim)<Door;
            dandelions = dandelions + alpha.*U.*(LB+rand(Popsize, Dim).*(UB-LB));
        else
            r=rand();  Rs=size(dandelions,1);
            stepsize=(Door*(1-r)+r)*(dandelions(randperm(Rs),:)-dandelions(randperm(Rs),:));
            dandelions=dandelions+stepsize;
        end
    
        dandelions = max(min(dandelions, UB), LB);   
        [Best_fitness,Best_position] = Elite_Cal(Fobj, dandelions, Popsize, Best_fitness, Best_position);
        Convergence_curve(t-1)=Best_fitness;
        Poppolation_history{t} = dandelions;
        t=t+1;
    end
end

function Positions=initialize(Popsize,Dim,LB,UB)
    Boundary_no= size(UB,2); % numnber of boundaries
    P=rand(Popsize,Dim);
    % 修正固定点（向量化方向）
    P(P == 0) = 0.1;
    P(P == 0.25) = 0.26;
    P(P == 0.5) = 0.51;
    P(P == 0.75) = 0.76;
    P(P == 1) = 0.9;
    % 应用混沌方程
    P = 4*P .*(1-P);
    if Boundary_no==1 %UB LB 均为一个数字 即所有列数据边界一致
        % 缩放到[LB,UB]内
        Positions = P.*(UB-LB)+LB;
    else %  每列数据有不同的边界约束
        for i=1:Dim
            ub_i=UB(i);
            lb_i=LB(i);
            Positions(:,i)=P(:,i).*(ub_i-lb_i)+lb_i;
        end
    end
end

function [Best_fitness, Best_position] = Elite_Cal(Fobj, dandelions, Popsize, Best_fitness, Best_position)
    % 计算所有种子的适应度（向量化计算提升效率）
    dandelionsFitness = zeros(Popsize, 1); % 改为列向量存储
    for i = 1:Popsize
        dandelionsFitness(i) = Fobj(dandelions(i, :));
    end
    
    % 同时获取最优解和最差解的索引
    [min_fitness, min_index] = min(dandelionsFitness);
    
    % 更新全局最优解
    if min_fitness < Best_fitness
        Best_position = dandelions(min_index, :);
        Best_fitness = min_fitness;
    end
end

function [z] = levy(n,m,beta)
% beta is set to 1.5 in this paper
num = gamma(1+beta)*sin(pi*beta/2);
den = gamma((1+beta)/2)*beta*2^((beta-1)/2);
sigma_u = (num/den)^(1/beta);
u = random('Normal',0,sigma_u,n,m);
v = random('Normal',0,1,n,m);
z =u./(abs(v).^(1/beta));
end

%%
function [A, B, C] = RndX(np, i)
    idx = 1:np;
    idx(i) = [];
    perm_idx = idx(randperm(np-1,3)); % 随机选3个不重复整数
    A = perm_idx(1);
    B = perm_idx(2);
    C = perm_idx(3);
end

function z=Unifrnd(a,b,c,dim)
% 生成[c×dim]均匀分布矩阵
z = a + (b-a).*rand(c,dim);
end

function [updated_pop, updated_fitness, memory_pop, memory_fitness] =Memory(current_pop, current_fitness, memory_pop, memory_fitness)
% 首次迭代初始化记忆
if isempty(memory_pop)
    memory_pop = current_pop;
    memory_fitness = current_fitness;
end

better_in_memory = (memory_fitness < current_fitness); % [Popsize, 1] 逻辑向量  Memory_fitness 1行Popsize列
dim = size(current_pop, 2);
memory_mask = repmat(better_in_memory, 1, dim); % [Popsize, dim] 矩阵

% 记忆决策（保留更优解）
updated_pop = memory_mask .* memory_pop + (~memory_mask) .* current_pop;
updated_fitness = better_in_memory .* memory_fitness + (~better_in_memory) .* current_fitness;

% 更新记忆
memory_pop = updated_pop;
memory_fitness = updated_fitness;
end