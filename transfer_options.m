function o=transfer_options(name,split,format)
%TRANSFER_OPTIONS Reproduce the MVMLPC code-transfer benchmark options.
% The input views must have been prepared as described in docs/data.md.
% For custom features use mv_options with transfer set to 'ridge'.
if nargin<3,format='TT';end
setup_mvmlpc();
assert(ismember(name,{'emotions','plant','scene','pascal07','mirflickr'}));
validateattributes(split,{'numeric'},{'integer','scalar','>=',1,'<=',5});
o=kais_config(name,true,split);
o.format=format;o.transfer='ridge';o.balance=true;o.gains=[0 .25 .5 1 2];
o=mv_options(o);
end
