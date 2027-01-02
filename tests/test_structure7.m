function test_structure7()
%TEST_STRUCTURE7 Explicit feature-tuple sum with at most one active view.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(7003,'twister');
worst=0;
for views=1:4
    n=7;Z=cell(1,views);
    for j=1:views
        Z{j}=[randn(n,1+mod(j,2)),ones(n,1)];
    end
    widths=cellfun(@(x)size(x,2),Z);
    for fmt={'TT','TR','CP'}
        rank=[2 1 4 3 1];rank=rank(1:views+1);
        if strcmp(fmt{1},'CP'),rank(:)=4;end
        o=mv_options(struct('format',fmt{1},'rank',rank,'warm',false));
        [F,c]=mv_start(Z,zeros(n,3),o,[]);
        B=randn(n,c.o*rank(end));
        S=mv_first_order(Z,F,c,B);
        ref=zeros(n,3);
        for t=0:prod(widths)-1
            k=t;active=0;phi=ones(n,1);P=eye(rank(1));
            for j=1:views
                i=1+mod(k,widths(j));k=floor(k/widths(j));
                active=active+(i~=widths(j));
                phi=phi.*Z{j}(:,i);
                C=F{j+1}(i,:);
                if c.cp
                    P=P*diag(C);
                else
                    P=P*reshape(C,rank(j),rank(j+1));
                end
            end
            if active<=1
                ref=ref+phi.*(B*(F{1}*kron(eye(c.o),P))');
            end
        end
        err=norm(S-ref,'fro')/max(1,norm(ref,'fro'));
        assert(err<1e-12);worst=max(worst,err);
        if views==1
            assert(norm(S-mv_forward(Z,F,c,B),'fro')<1e-12);
        end
    end
end
fprintf('PASS TT, TR and CP additive contractions, worst relative error %.3g.\n',worst);
end
