! Diagnostic network driver for the upstream project's own Muskingum-Cunge kernel.
! Inputs are ordered from headwaters to terminal faces. Discharge is in m3/s.
subroutine network(n, hours, steps, delay, downstream, params, lateral, outlet, status) bind(c)
  use, intrinsic :: iso_c_binding, only: c_float, c_double, c_int
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use muskingcunge_module, only: muskingcungenwm
  implicit none
  integer(c_int), value :: n, hours, steps, delay
  integer(c_int), intent(in) :: downstream(n)
  real(c_float), intent(in) :: params(8,n), lateral(n,hours)
  real(c_double), intent(out) :: outlet(3,hours)
  integer(c_int), intent(out) :: status(3)
  real(c_float) :: qup(n), quc(n), qdp(n), qdc(n), velocity(n), h(n)
  real(c_float) :: dt, qlat, q, v, depth, ck, cn, x, incoming
  real(c_double) :: old_sum, last_sum, mean_sum
  integer :: i,j,t,k
  status = 0
  dt = 3600.0_c_float / steps
  qdp = 0
  qup = 0
  velocity = 0
  h = 0
  last_sum = 0
  do t = 1, hours
    mean_sum = 0
    old_sum = last_sum
    do k = 1, steps
      last_sum = 0
      quc = 0
      do i = 1,n
        qlat = lateral(i,t)
        incoming = merge(qup(i), quc(i), delay/=0)
        q = 0
        v = 0
        depth = 0
        ! Avoid calling the upstream positive-flow branch on completely dry cells.
        if (max(qlat,incoming,qup(i),qdp(i)) > 0) then
          call muskingcungenwm(dt, qup(i), incoming, qdp(i), qlat, &
            params(1,i), params(2,i), params(3,i), params(4,i), params(5,i), &
            params(6,i), params(7,i), params(8,i), velocity(i), h(i), q, v, depth, ck, cn, x)
          if (.not.ieee_is_finite(q) .or. .not.ieee_is_finite(v) .or. &
              .not.ieee_is_finite(depth) .or. q < 0 .or. depth < 0) then
            status = [i,k,t]
            return
          endif
        endif
        qdc(i) = q
        velocity(i) = v
        h(i) = depth
        j = downstream(i)
        if (j > 0) then
          quc(j) = quc(j) + q
        else
          last_sum = last_sum + q
        endif
      enddo
      mean_sum = mean_sum + last_sum / steps
      qdp = qdc
      qup = quc
    enddo
    ! Right endpoint means, trapezoidal hourly means and terminal samples.
    outlet(:,t) = [mean_sum, mean_sum+(old_sum-last_sum)/(2*steps),last_sum]
  enddo
end subroutine network
