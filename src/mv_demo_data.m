function [X,Y,I,J,T]=mv_demo_data()
%MV_DEMO_DATA Two aligned views and five binary labels with a fixed split.
previous=rng;restore=onCleanup(@()rng(previous)); %#ok<NASGU>
rng(31415,'twister');
n=300;
A=randn(n,8); B=randn(n,6);
signal=A(:,1:5)+.7*B(:,1:5)+.45*A(:,2:6).*B(:,1:5);
X={A,B};
Y=double(signal+.35*randn(size(signal))>[.2 .5 0 .4 .7]);
order=randperm(n);
I=order(1:180);J=order(181:240);T=order(241:end);
end
